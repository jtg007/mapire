//! Centered inline Welcome Card displayed inside the 3D viewport when a map is completely empty
//! (`0 blocks`, `0 entities`), replacing a blank black canvas + scary red `1 Err` Guardian badge
//! (`BAUPLAN.md` Paket 3.2c). Rendered as an inline `egui::Area` (zero modal popups per §8).

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Order, Rect, RichText, Role, Sense,
    Stroke, StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::icons::{IconKind, paint_icon, paint_omni_logo};
use crate::gui::state::{EditorUiState, ToolKind};
use crate::gui::studio_controls::{recessed_well_frame, truncate_to_width};
use crate::gui::theme;

/// Returns `true` when the contextual empty-map Welcome Card should be shown inside the viewport.
pub(crate) fn should_show_welcome_card(state: &EditorUiState, session: &Session) -> bool {
    session.map().blocks.is_empty()
        && session.map().entities.is_empty()
        && !state.welcome_dismissed
        && state.tool == ToolKind::Select
        && !state.settings.open
        && !state.starter.open
        && !state.show_search
        && !state.show_project_popover
        && !state.show_cheatsheet
        && !state.show_about_card
        && !state.show_guardian_popover
        && !state.show_agent_popover
        && !state.show_compile_popover
        && !state.terrain_sculpt.landscape.open
        && !state.terrain_sculpt.dressing.open
        && !state.studio_42b.empires_61b.open
        && !state.studio_42b.tactics_62.open
        && !state.studio_42b.world_63b.open
        && !state.studio_42b.assets_71a.open
        && state.hovered_drop_path.is_none()
        && state.pending_discard.is_none()
        && state.leak_banner.is_none()
}

/// Paints the centered Welcome Card with 3 1-click onboarding CTAs + 4-line quick guide.
pub(crate) fn draw_welcome_card(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
    s: UiStrings,
) {
    if !should_show_welcome_card(state, session) {
        return;
    }
    let card_w = 432.0_f32.min((panel_rect.width() - 32.0).max(260.0));
    let est_h = 396.0_f32
        + if state.settings.empires_missing() {
            77.0
        } else {
            0.0
        }
        + if state.settings.keymap_chosen {
            0.0
        } else {
            62.0
        };
    let x = panel_rect.center().x - card_w * 0.5;
    // Keep the shortcut hint line below the card readable on small windows.
    let y = (panel_rect.center().y - est_h * 0.5 + 14.0)
        .min(panel_rect.bottom() - est_h - 46.0)
        .max(panel_rect.top() + 48.0);

    egui::Area::new(egui::Id::unique("omni_empty_welcome_card"))
        .fixed_pos(pos2(x.max(panel_rect.left() + 12.0), y))
        .order(Order::Middle)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(0x14, 0x17, 0x20, 0xEE))
                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(Margin::same(18))
                .show(ui, |ui| {
                    let inner_w = (card_w - 36.0).max(220.0);
                    ui.set_width(inner_w);
                    ui.spacing_mut().item_spacing.y = 8.0;

                    // Header: brand emblem + bilingual title & subtitle
                    ui.horizontal(|ui| {
                        let (lrect, _) = ui.allocate_exact_size(vec2(24.0, 24.0), Sense::hover());
                        paint_omni_logo(ui.painter(), lrect);
                        ui.add_space(4.0);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 1.0;
                            ui.label(
                                RichText::new(s.welcome_title)
                                    .size(15.0)
                                    .color(theme::TEXT_TITLE)
                                    .strong(),
                            );
                            ui.label(
                                RichText::new(s.welcome_subtitle)
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                    });

                    ui.add_space(2.0);

                    crate::gui::settings_sheet::draw_first_start_rows(ui, inner_w, state, actions);

                    // 3 Clear 1-Click Start CTAs
                    if welcome_cta_card(
                        ui,
                        inner_w,
                        IconKind::GuardianShield,
                        s.welcome_starter_title,
                        s.welcome_starter_sub,
                        true,
                    ) {
                        actions.push(UiAction::NewEmpiresStarter);
                    }
                    if welcome_cta_card(
                        ui,
                        inner_w,
                        IconKind::ShelfDrawer,
                        s.welcome_open_title,
                        s.welcome_open_sub,
                        false,
                    ) {
                        actions.push(UiAction::OpenProject);
                    }
                    if welcome_cta_card(
                        ui,
                        inner_w,
                        IconKind::HutGable,
                        s.welcome_practice_title,
                        s.welcome_practice_sub,
                        false,
                    ) {
                        actions.push(UiAction::NewPracticeRoom);
                    }

                    // Recessed 4-Line Quick Guide
                    recessed_well_frame(10).show(ui, |ui| {
                        ui.set_width((inner_w - 22.0).max(180.0));
                        ui.spacing_mut().item_spacing.y = 4.0;
                        ui.label(
                            RichText::new(s.welcome_guide_title)
                                .size(9.5)
                                .color(theme::TEXT_SUBTLE)
                                .strong(),
                        );
                        let steps = match state.lang {
                            Lang::De => [
                                ("RMT + WASD", "Im 3D-Bild fliegen & umschauen"),
                                ("B + Ziehen", "Block, Wand, Boden oder Raum bauen"),
                                ("V / R / 3", "Auswahl, Drehen & Flächen ziehen"),
                                ("Strg+K / F9", "Schnellsuche & direkt in Empires testen"),
                            ],
                            Lang::En => [
                                ("RMB + WASD", "Fly & look around the 3D viewport"),
                                ("B + Drag", "Create a block, wall, floor, or room"),
                                ("V / R / 3", "Select, rotate, and pull faces"),
                                ("Ctrl+K / F9", "Quick search & Play directly in Empires"),
                            ],
                        };
                        for (keys, desc) in steps {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                ui.add_sized(
                                    vec2(78.0, 15.0),
                                    egui::Label::new(
                                        RichText::new(keys)
                                            .monospace()
                                            .size(10.0)
                                            .color(theme::ACCENT),
                                    ),
                                );
                                ui.label(RichText::new(desc).size(10.5).color(theme::TEXT));
                            });
                        }
                    });

                    // Subtle inline dismiss link for users who want an empty canvas
                    ui.vertical_centered(|ui| {
                        let resp = ui.add(
                            egui::Button::new(
                                RichText::new(s.welcome_dismiss)
                                    .size(11.0)
                                    .color(theme::TEXT_MUTED),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE),
                        );
                        if resp.clicked() {
                            state.welcome_dismissed = true;
                        }
                    });
                });
        });
}

fn welcome_cta_card(
    ui: &mut Ui,
    width: f32,
    icon: IconKind,
    title: &str,
    sub: &str,
    primary: bool,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 46.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, title));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border, icon_col) = if primary {
            if resp.hovered() {
                (theme::PLAY_BG_HOVER, theme::ACCENT, theme::PLAY_TEXT)
            } else {
                (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
            }
        } else if resp.hovered() {
            (theme::SURFACE_HOVER, theme::ACCENT, theme::ACCENT)
        } else {
            (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED)
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let badge =
            Rect::from_center_size(pos2(rect.left() + 22.0, rect.center().y), vec2(26.0, 26.0));
        p.rect_filled(
            badge,
            CornerRadius::same(5),
            Color32::from_rgba_unmultiplied(0xFF, 0xFF, 0xFF, if primary { 0x16 } else { 0x0A }),
        );
        paint_icon(p, badge.shrink(5.5), icon, icon_col);

        let tx = rect.left() + 44.0;
        let max_tw = (rect.right() - tx - 22.0).max(60.0);
        let t_font = FontId::proportional(12.5);
        let s_font = FontId::proportional(10.5);
        p.text(
            pos2(tx, rect.top() + 15.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, title, &t_font, max_tw),
            t_font,
            if primary {
                theme::PLAY_TEXT
            } else {
                theme::TEXT_TITLE
            },
        );
        p.text(
            pos2(tx, rect.bottom() - 13.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, sub, &s_font, max_tw),
            s_font,
            if primary {
                Color32::from_rgb(0xC6, 0xDF, 0xF8)
            } else {
                theme::TEXT_MUTED
            },
        );
        p.text(
            pos2(rect.right() - 12.0, rect.center().y),
            Align2::CENTER_CENTER,
            "›",
            FontId::proportional(16.0),
            if resp.hovered() || primary {
                theme::TEXT_TITLE
            } else {
                theme::TEXT_SUBTLE
            },
        );
    }
    if resp.clicked() {
        ui.ctx().request_repaint();
        true
    } else {
        false
    }
}
