//! Searchable Empires & HL2 6-face Skybox (`skyname`) picker for the Left Studio Dock `World` tab.

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Role, Sense, Stroke, Ui, WidgetInfo,
    pos2, vec2,
};
use omni_session::{Session, global_asset_catalog};

use crate::gui::chrome::UiAction;
use crate::gui::dock_cards::dock_eyebrow;
use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::state::EditorUiState;
use crate::gui::studio_63b_state::UiAction63b;
use crate::gui::studio_controls::{studio_search_bar, truncate_to_width};
use crate::gui::theme;

const WELL_BG: Color32 = Color32::from_rgb(0x16, 0x18, 0x1E);
const WELL_BORDER: Color32 = Color32::from_rgb(0x28, 0x2C, 0x36);

/// Draws the searchable Source `skyname` selector inside the `World` dock tab, listing all
/// complete 6-face skyboxes mounted from Empires & HL2 VPKs (or built-in fallback skies offline).
pub fn draw_world_skybox_picker(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    s: &UiStrings,
    actions: &mut Vec<UiAction>,
) {
    let skies = global_asset_catalog().list_skyboxes();
    let active_sky = session
        .map()
        .world_properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("skyname"))
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "sky_day01_01".to_owned());

    let de = state.lang == Lang::De;
    let custom_lbl = if de { "+ Eigene" } else { "+ Custom" };
    let custom_tip = if de {
        "Eigene 360°-Skybox erstellen & importieren (HDR/LDR Panorama)"
    } else {
        "Create & import a custom 360° skybox (HDR/LDR panorama)"
    };
    ui.horizontal(|ui| {
        dock_eyebrow(ui, s.sec_skybox);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let active_editor = state.studio_42b.world_63b.open;
            if custom_skybox_pill_btn(ui, custom_lbl, active_editor)
                .on_hover_text(custom_tip)
                .clicked()
            {
                actions.push(UiAction::Action63b(UiAction63b::OpenCustomSkyboxEditor));
            }
        });
    });
    ui.add_space(2.0);

    // One row with the sky of this map. The long list only shows up when it is wanted.
    let open = state.skybox_list_open;
    if current_sky_row(ui, &active_sky, open, de).clicked() {
        state.skybox_list_open = !open;
    }
    if !state.skybox_list_open {
        return;
    }
    ui.add_space(4.0);

    studio_search_bar(
        ui,
        "omni_world_skybox_filter",
        &mut state.skybox_query,
        s.skybox_filter_hint,
        state.lang == Lang::De,
    );
    ui.add_space(4.0);

    let q = state.skybox_query.trim().to_ascii_lowercase();
    let filtered: Vec<&String> = skies
        .iter()
        .filter(|name| q.is_empty() || name.contains(&q))
        .collect();

    Frame::NONE
        .fill(WELL_BG)
        .stroke(Stroke::new(1.0, WELL_BORDER))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(0, 2))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            egui::ScrollArea::vertical()
                .id_salt("omni_world_skybox_scroll")
                .max_height(136.0)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    if filtered.is_empty() {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.add_space(8.0);
                            ui.label(
                                egui::RichText::new(s.empty_search)
                                    .size(10.5)
                                    .color(theme::TEXT_MUTED),
                            );
                        });
                        ui.add_space(6.0);
                        return;
                    }
                    let row_w = ui.available_width();
                    for sky in filtered {
                        let is_active = sky.eq_ignore_ascii_case(&active_sky);
                        let is_custom = global_asset_catalog().is_custom_skybox(sky);
                        if skybox_list_row(ui, row_w, sky, is_active, is_custom).clicked() {
                            actions.push(UiAction::SetSkybox(sky.clone()));
                        }
                    }
                });
        });
}

fn current_sky_row(ui: &mut Ui, sky: &str, open: bool, de: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 26.0), Sense::click());
    let label = if de { "Himmel wählen" } else { "Choose Sky" };
    resp.widget_info(|| WidgetInfo::selected(Role::Button, true, open, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if resp.hovered() {
            (theme::SURFACE_HOVER, theme::BORDER_STRONG)
        } else {
            (WELL_BG, WELL_BORDER)
        };
        let stroke = Stroke::new(1.0, border);
        p.rect(rect, 6.0, bg, stroke, egui::StrokeKind::Inside);
        p.circle_filled(
            pos2(rect.left() + 12.0, rect.center().y),
            4.0,
            skybox_swatch_meta(sky).0,
        );
        let font = FontId::proportional(11.5);
        p.text(
            pos2(rect.left() + 22.0, rect.center().y),
            Align2::LEFT_CENTER,
            truncate_to_width(p, sky, &font, (rect.width() - 46.0).max(40.0)),
            font,
            theme::TEXT_TITLE,
        );
        fold_arrow(p, pos2(rect.right() - 13.0, rect.center().y), open);
    }
    resp.on_hover_text(label)
}

/// Small painted arrow: down while folded out, otherwise to the right.
pub(crate) fn fold_arrow(p: &egui::Painter, c: egui::Pos2, open: bool) {
    let arrow = if open {
        [vec2(-5.0, -2.5), vec2(0.0, 2.5), vec2(5.0, -2.5)]
    } else {
        [vec2(-2.5, -5.0), vec2(2.5, 0.0), vec2(-2.5, 5.0)]
    };
    let line = Stroke::new(1.6, theme::TEXT_MUTED);
    p.line_segment([c + arrow[0], c + arrow[1]], line);
    p.line_segment([c + arrow[1], c + arrow[2]], line);
}

fn custom_skybox_pill_btn(ui: &mut Ui, label: &str, active: bool) -> egui::Response {
    let font = FontId::proportional(9.5);
    let text_w = ui.fonts_mut(|f| {
        f.layout_no_wrap(label.to_owned(), font.clone(), theme::TEXT)
            .size()
            .x
    });
    let (rect, resp) =
        ui.allocate_exact_size(vec2((text_w + 12.0).max(52.0), 17.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border, fg) = if active {
            (theme::ACCENT_SOFT, theme::ACCENT, theme::TEXT_TITLE)
        } else if resp.hovered() {
            (theme::SURFACE_HOVER, theme::ACCENT, theme::TEXT_TITLE)
        } else {
            (
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
                theme::SUCCESS_TEXT,
            )
        };
        p.rect_filled(rect, CornerRadius::same(4), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0, border),
            egui::StrokeKind::Inside,
        );
        p.text(rect.center(), Align2::CENTER_CENTER, label, font, fg);
    }
    resp
}

fn skybox_list_row(
    ui: &mut Ui,
    width: f32,
    skyname: &str,
    active: bool,
    is_custom: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click());
    let a11y_label = if is_custom {
        format!("{skyname} CUSTOM")
    } else {
        skyname.to_owned()
    };
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &a11y_label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if active {
            p.rect_filled(rect, CornerRadius::ZERO, theme::ACCENT_SOFT);
            p.rect_filled(
                egui::Rect::from_min_max(rect.min, pos2(rect.left() + 2.5, rect.bottom())),
                CornerRadius::ZERO,
                theme::ACCENT,
            );
        } else if resp.hovered() {
            p.rect_filled(rect, CornerRadius::ZERO, theme::SURFACE_HOVER);
        }

        let (swatch_dot, stock_badge) = skybox_swatch_meta(skyname);
        let dot_col = if is_custom {
            theme::SUCCESS
        } else {
            swatch_dot
        };
        p.circle_filled(pos2(rect.left() + 11.0, rect.center().y), 3.5, dot_col);
        p.text(
            pos2(rect.left() + 20.0, rect.center().y),
            Align2::LEFT_CENTER,
            skyname,
            FontId::monospace(10.5),
            if active || resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
        if is_custom {
            let pill = egui::Rect::from_center_size(
                pos2(rect.right() - 28.0, rect.center().y),
                vec2(44.0, 14.0),
            );
            p.rect_filled(pill, CornerRadius::same(3), theme::SUCCESS_BG);
            p.rect_stroke(
                pill,
                CornerRadius::same(3),
                Stroke::new(1.0, theme::SUCCESS_BORDER),
                egui::StrokeKind::Inside,
            );
            p.text(
                pill.center(),
                Align2::CENTER_CENTER,
                "CUSTOM",
                FontId::monospace(8.0),
                theme::SUCCESS_TEXT,
            );
        } else {
            p.text(
                pos2(rect.right() - 8.0, rect.center().y),
                Align2::RIGHT_CENTER,
                stock_badge,
                FontId::monospace(8.5),
                if active {
                    theme::ACCENT
                } else {
                    theme::TEXT_MUTED
                },
            );
        }
    }
    resp
}

fn skybox_swatch_meta(skyname: &str) -> (Color32, &'static str) {
    let low = skyname.to_ascii_lowercase();
    let badge = if low.starts_with("empsky_")
        || low.starts_with("sky1")
        || low.starts_with("sky2")
        || low.starts_with("sky9")
        || low.starts_with("cloudy_")
    {
        "EMP"
    } else {
        "HL2"
    };
    let dot = if low.contains("sunset") || low.contains("02_06") || low.contains("02_09") {
        Color32::from_rgb(0xE8, 0x8C, 0x4E)
    } else if low.contains("overcast") || low.contains("01_09") || low.contains("borealis") {
        Color32::from_rgb(0x7C, 0x90, 0xA6)
    } else if low.contains("wasteland") || low.contains("day03") || low.contains("yellow") {
        Color32::from_rgb(0xD4, 0xA6, 0x58)
    } else {
        Color32::from_rgb(0x5B, 0x9C, 0xE6)
    };
    (dot, badge)
}
