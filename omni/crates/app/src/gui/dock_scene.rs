//! Scene Outliner tab inside the Left Studio Dock (split from `dock_cards.rs`).

use egui::{
    Align2, Color32, CornerRadius, FontId, Rect, Role, Sense, Stroke, StrokeKind, Ui, WidgetInfo,
    pos2, vec2,
};
use omni_session::Session;

use crate::gui::chrome::UiAction;
use crate::gui::dock_visgroups::draw_visgroups_tab_body;
use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::SceneSubTab;
use crate::gui::studio_controls::{
    ROW_DIVIDER, ROW_HOVER, ROW_SELECTED, SegItem, WELL_BORDER, recessed_well_frame,
    segmented_switch, studio_search_bar, truncate_to_width,
};
use crate::gui::theme;

/// Draws the `Scene` tab inside the Left Studio Dock: pinned studio search bar, flush visibility
/// action strip, and recessed scrollable flat-row Outliner well.
pub fn draw_scene_tab_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    s: &UiStrings,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let full_w = ui.available_width();
    let sub_tabs = [
        SegItem {
            label: if de { "Liste" } else { "List" },
            active: state.studio_42b.scene_sub_tab == SceneSubTab::Outliner,
            enabled: true,
        },
        SegItem {
            label: "Visgroups",
            active: state.studio_42b.scene_sub_tab == SceneSubTab::Visgroups,
            enabled: true,
        },
    ];
    if let Some(idx) = segmented_switch(ui, "omni_scene_sub_tab", full_w, 24.0, &sub_tabs) {
        state.studio_42b.scene_sub_tab = if idx == 0 {
            SceneSubTab::Outliner
        } else {
            SceneSubTab::Visgroups
        };
    }
    ui.add_space(5.0);
    if state.studio_42b.scene_sub_tab == SceneSubTab::Visgroups {
        draw_visgroups_tab_body(ui, state, session, actions);
        return;
    }

    studio_search_bar(
        ui,
        "omni_scene_filter",
        &mut state.scene_filter,
        s.scene_filter_hint,
        de,
    );
    ui.add_space(5.0);

    let gap = 4.0;
    let (row, _) = ui.allocate_exact_size(vec2(full_w, 24.0), Sense::hover());
    let cell_w = (full_w - gap * 2.0) / 3.0;
    let vis_btns = [
        (s.scene_hide, UiAction::HideSelected),
        (s.scene_isolate, UiAction::IsolateSelected),
        (s.scene_show_all, UiAction::UnhideAll),
    ];
    for (idx, (lbl, act)) in vis_btns.into_iter().enumerate() {
        let x0 = row.left() + idx as f32 * (cell_w + gap);
        let x1 = if idx == 2 { row.right() } else { x0 + cell_w };
        let rect = Rect::from_min_max(pos2(x0, row.top()), pos2(x1, row.bottom()));
        let resp = ui.interact(
            rect,
            ui.make_persistent_id(("omni_scene_vis", idx)),
            Sense::click(),
        );
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, lbl));
        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            let (bg, border, fg) = if resp.hovered() {
                (
                    theme::SURFACE_HOVER,
                    theme::BORDER_STRONG,
                    theme::TEXT_TITLE,
                )
            } else {
                (
                    Color32::from_rgb(0x1B, 0x1E, 0x25),
                    WELL_BORDER,
                    theme::TEXT_MUTED,
                )
            };
            p.rect(
                rect,
                CornerRadius::same(4),
                bg,
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            );
            p.text(
                rect.center(),
                Align2::CENTER_CENTER,
                lbl,
                FontId::proportional(10.5),
                fg,
            );
        }
        if crate::gui::help_tips::with_help_tip(resp, ui, lbl).clicked() {
            actions.push(act);
        }
    }
    ui.add_space(5.0);
    let report_lbl = match state.lang {
        Lang::De => "Entity-Bericht",
        Lang::En => "Entity Report",
    };
    let rep_btn = ui.add_sized([full_w, 22.0], egui::Button::new(report_lbl));
    if crate::gui::help_tips::with_help_tip(rep_btn, ui, report_lbl).clicked() {
        actions.push(UiAction::ToggleEntityReport);
    }
    ui.add_space(4.0);

    let q = state.scene_filter.trim().to_lowercase();
    let selected = session.selection();
    let list_h = (ui.available_height() - 2.0).max(36.0);

    recessed_well_frame(0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        egui::ScrollArea::vertical()
            .id_salt("omni_scene_outliner_scroll")
            .auto_shrink([false, false])
            .min_scrolled_height(list_h.min(64.0))
            .max_height(list_h)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 0.0;
                for block in &session.map().blocks {
                    let label = block.name.as_deref().unwrap_or(&block.id);
                    if !q.is_empty() && !label.to_lowercase().contains(&q) {
                        continue;
                    }
                    let is_sel = selected.contains(&block.id);
                    if scene_outliner_row(ui, label, "BLK", theme::TEXT_MUTED, is_sel).clicked() {
                        actions.push(UiAction::SelectIds(vec![block.id.clone()]));
                    }
                }
                for ent in &session.map().entities {
                    let label = ent.name.as_deref().unwrap_or(&ent.classname);
                    if !q.is_empty()
                        && !label.to_lowercase().contains(&q)
                        && !ent.classname.to_lowercase().contains(&q)
                    {
                        continue;
                    }
                    let is_sel = selected.contains(&ent.id);
                    if scene_outliner_row(ui, label, &ent.classname, theme::ACCENT, is_sel)
                        .clicked()
                    {
                        actions.push(UiAction::SelectIds(vec![ent.id.clone()]));
                    }
                }
            });
    });
}

fn scene_outliner_row(
    ui: &mut Ui,
    label: &str,
    sub: &str,
    dot_col: Color32,
    selected: bool,
) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 26.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if selected {
            p.rect_filled(rect, CornerRadius::ZERO, ROW_SELECTED);
            let rail = Rect::from_min_max(
                pos2(rect.left(), rect.top() + 2.0),
                pos2(rect.left() + 2.5, rect.bottom() - 2.0),
            );
            p.rect_filled(rail, CornerRadius::same(1), theme::ACCENT);
        } else if resp.hovered() {
            p.rect_filled(rect, CornerRadius::ZERO, ROW_HOVER);
        }
        p.line_segment(
            [
                pos2(rect.left() + 8.0, rect.bottom() - 0.5),
                pos2(rect.right() - 8.0, rect.bottom() - 0.5),
            ],
            Stroke::new(1.0, ROW_DIVIDER),
        );
        p.circle_filled(pos2(rect.left() + 11.0, rect.center().y), 2.8, dot_col);
        let sub_font = FontId::monospace(9.5);
        let sub_display = truncate_to_width(p, sub, &sub_font, 94.0);
        let sub_w = p
            .layout_no_wrap(sub_display.clone(), sub_font.clone(), theme::TEXT_SUBTLE)
            .size()
            .x;
        let lbl_font = FontId::proportional(11.0);
        let lbl_max_w = (rect.width() - 32.0 - sub_w).max(52.0);
        p.text(
            pos2(rect.left() + 20.0, rect.center().y),
            Align2::LEFT_CENTER,
            truncate_to_width(p, label, &lbl_font, lbl_max_w),
            lbl_font,
            if selected {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
        p.text(
            pos2(rect.right() - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            sub_display,
            sub_font,
            theme::TEXT_SUBTLE,
        );
    }
    resp
}
