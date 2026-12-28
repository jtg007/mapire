//! Contextual Left Studio Dock panel for the `M` 3D-Chalk annotation tool (`Paket 8.1`).

use egui::{
    Align2, Button, Color32, CornerRadius, FontId, RichText, Role, Sense, Stroke, StrokeKind,
    TextEdit, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{ChalkAuthor, ChalkKind, ChalkMarker, Session};

use crate::gui::chrome::UiAction;
use crate::gui::dock_cards::dock_eyebrow;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::chip;
use crate::gui::state::{EditorUiState, ToolKind};
use crate::gui::studio_81_state::{CHALK_PALETTE, UiAction81, chalk_color_name};
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::theme;

/// Renders the contextual Left Dock body when `ToolKind::Chalk` (`M`) is active.
pub(crate) fn draw_chalk_dock_panel(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    let cw = ui.available_width();
    let markers = session.chalk_markers();

    ui.spacing_mut().item_spacing.y = 4.0;
    dock_eyebrow(ui, t("3D-KREIDE (M)", "3D CHALK (M)"));
    draw_kind_row(ui, cw, state, de);
    dock_eyebrow(ui, t("FARBE", "COLOR"));
    draw_swatch_row(ui, cw, state, de);

    let lbl = ui.label(
        RichText::new(t("Notiz-Label", "Note Label"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let hint = t("z.B. Wandlücke prüfen", "e.g. check wall gap");
    ui.add(
        TextEdit::singleline(&mut state.chalk_81.label_draft)
            .desired_width(cw)
            .hint_text(hint),
    )
    .labelled_by(lbl.id);

    ui.add_space(2.0);
    dock_eyebrow(ui, t("MARKIERUNGEN", "MARKERS"));
    if markers.is_empty() {
        let empty = t(
            "Noch keine Markierungen. Im Viewport klicken oder ziehen.",
            "No markers yet. Click or drag in the viewport.",
        );
        ui.label(RichText::new(empty).size(10.5).color(theme::TEXT_SUBTLE));
    } else {
        for marker in markers {
            draw_marker_row(ui, cw, marker, de, actions);
        }
    }

    ui.add_space(4.0);
    let clear_btn = ui.add_enabled(
        !markers.is_empty(),
        Button::new(
            RichText::new(t("Alle löschen", "Clear all"))
                .size(11.0)
                .color(theme::TEXT),
        )
        .fill(theme::SURFACE_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_SM)
        .min_size(vec2(cw, 24.0)),
    );
    if clear_btn.clicked() {
        actions.push(UiAction::Action81(UiAction81::ClearChalk));
    }
    let back_lbl = t("Auswahl (V)", "Select (V)");
    let back_txt = RichText::new(back_lbl)
        .size(11.0)
        .color(theme::ACCENT)
        .strong();
    let back_btn = Button::new(back_txt)
        .fill(theme::ACCENT_SOFT)
        .stroke(Stroke::new(1.0, theme::ACCENT))
        .corner_radius(theme::RADIUS_SM)
        .min_size(vec2(cw, 24.0));
    if crate::gui::help_tips::with_help_tip(ui.add(back_btn), ui, back_lbl).clicked() {
        state.activate_tool(ToolKind::Select);
    }
}

fn draw_kind_row(ui: &mut Ui, cw: f32, state: &mut EditorUiState, de: bool) {
    let kinds = [
        (ChalkKind::Pin, if de { "Punkt" } else { "Pin" }),
        (ChalkKind::Box, "Box"),
        (ChalkKind::Arrow, if de { "Pfeil" } else { "Arrow" }),
    ];
    let kw = ((cw - 6.0) / 3.0).floor().max(48.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for (i, &(kind, lbl)) in kinds.iter().enumerate() {
            let wi = last_span(i == 2, cw, kw, 2, 3.0);
            if chip(
                ui,
                wi,
                22.0,
                lbl,
                state.chalk_81.kind == kind,
                Some(theme::WARN),
            )
            .clicked()
            {
                state.chalk_81.kind = kind;
                state.chalk_81.clear_drag();
            }
        }
    });
}

fn draw_swatch_row(ui: &mut Ui, cw: f32, state: &mut EditorUiState, de: bool) {
    let sw_w = ((cw - 9.0) * 0.25).floor().max(32.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for (idx, &rgba) in CHALK_PALETTE.iter().enumerate() {
            let wi = last_span(idx == 3, cw, sw_w, 3, 3.0);
            let color = rgba_to_c32(rgba);
            let active = (state.chalk_81.color_idx % CHALK_PALETTE.len()) == idx;
            let (rect, resp) = ui.allocate_exact_size(vec2(wi, 22.0), Sense::click());
            let name = chalk_color_name(idx, de);
            resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, name));
            let resp = resp.on_hover_text(name);
            if ui.is_rect_visible(rect) {
                let p = ui.painter();
                let (bg, bd) = row_colors(active, resp.hovered(), color);
                let w = if active { 1.5 } else { 1.0 };
                p.rect(
                    rect,
                    theme::RADIUS_SM,
                    bg,
                    Stroke::new(w, bd),
                    StrokeKind::Inside,
                );
                p.rect_filled(rect.shrink(4.0), CornerRadius::same(3), color);
            }
            if resp.clicked() {
                state.chalk_81.color_idx = idx;
            }
        }
    });
}

fn draw_marker_row(
    ui: &mut Ui,
    cw: f32,
    marker: &ChalkMarker,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let tag = if marker.author == ChalkAuthor::Agent {
        "A"
    } else {
        "H"
    };
    let kind_lbl = match (marker.kind, de) {
        (ChalkKind::Pin, true) => "Punkt",
        (ChalkKind::Pin, false) => "Pin",
        (ChalkKind::Box, _) => "Box",
        (ChalkKind::Arrow, true) => "Pfeil",
        (ChalkKind::Arrow, false) => "Arrow",
    };
    let text = if marker.label.is_empty() {
        format!("[{tag}] {kind_lbl}")
    } else {
        format!("[{tag}] {}", marker.label)
    };
    let col = rgba_to_c32(marker.color);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let (rect, resp) =
            ui.allocate_exact_size(vec2((cw - 27.0).max(80.0), 22.0), Sense::click());
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &text));
        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            let (bg, bd) = row_colors(false, resp.hovered(), col);
            let bd = if resp.hovered() { col } else { bd };
            p.rect(
                rect,
                theme::RADIUS_SM,
                bg,
                Stroke::new(1.0, bd),
                StrokeKind::Inside,
            );
            p.circle_filled(pos2(rect.left() + 9.0, rect.center().y), 3.5, col);
            let font = FontId::proportional(10.5);
            let fit = truncate_to_width(p, &text, &font, (rect.width() - 22.0).max(32.0));
            let fg = if resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            };
            p.text(
                pos2(rect.left() + 17.0, rect.center().y),
                Align2::LEFT_CENTER,
                fit,
                font,
                fg,
            );
        }
        if resp.clicked() {
            actions.push(UiAction::Action81(UiAction81::FocusChalk(
                marker.id.clone(),
            )));
        }
        let del = Button::new(RichText::new("X").size(10.0).color(theme::TEXT_MUTED))
            .fill(theme::SURFACE_INPUT)
            .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
            .corner_radius(theme::RADIUS_SM)
            .min_size(vec2(22.0, 22.0));
        let del_resp = ui.add(del);
        let del_lbl = if de {
            format!("Markierung löschen: {text}")
        } else {
            format!("Delete marker: {text}")
        };
        del_resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, &del_lbl));
        if del_resp.clicked() {
            actions.push(UiAction::Action81(UiAction81::DeleteChalk(
                marker.id.clone(),
            )));
        }
    });
}

fn last_span(is_last: bool, total: f32, item: f32, prev_count: usize, gap: f32) -> f32 {
    if is_last {
        (total - (item + gap) * prev_count as f32).max(item)
    } else {
        item
    }
}

fn row_colors(active: bool, hovered: bool, accent: Color32) -> (Color32, Color32) {
    let bg = if active || hovered {
        theme::SURFACE_HOVER
    } else {
        theme::SURFACE_INPUT
    };
    let bd = if active {
        theme::TEXT_TITLE
    } else if hovered {
        accent
    } else {
        theme::BORDER_INPUT
    };
    (bg, bd)
}

fn rgba_to_c32(c: [f32; 4]) -> Color32 {
    Color32::from_rgb(
        (c[0] * 255.0) as u8,
        (c[1] * 255.0) as u8,
        (c[2] * 255.0) as u8,
    )
}
