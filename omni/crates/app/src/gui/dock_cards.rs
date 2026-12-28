use egui::{
    Align2, Color32, CornerRadius, FontId, Rect, RichText, Role, Sense, Stroke, StrokeKind, Ui,
    WidgetInfo, pos2, vec2,
};
use omni_session::Session;

use crate::gui::chrome::UiAction;
pub use crate::gui::dock_scene::draw_scene_tab_body;
use crate::gui::i18n::UiStrings;
use crate::gui::icons::{IconKind, paint_icon};
use crate::gui::presets::SmartPreset;
use crate::gui::state::{EditorUiState, PlacementKind, ToolKind};
use crate::gui::studio_controls::{ROW_DIVIDER, ROW_HOVER, recessed_well_frame, truncate_to_width};
use crate::gui::theme;

/// Draws the `Build` tab catalog inside the Left Studio Dock: visual illustrated Empires Prefab
/// cards, procedural Alpine Terrain & Road generator card, and recessed Active Palette well.
pub fn draw_build_tab_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    s: &UiStrings,
    actions: &mut Vec<UiAction>,
) {
    dock_eyebrow(ui, s.sec_prefabs);
    ui.add_space(2.0);

    let prefabs = [
        (
            SmartPreset::SealedHut,
            IconKind::HutGable,
            s.card_hut_title,
            s.card_hut_sub,
            theme::ACCENT,
        ),
        (
            SmartPreset::HeavyTankGate,
            IconKind::TankArch,
            s.card_gate_title,
            s.card_gate_sub,
            theme::WARN,
        ),
        (
            SmartPreset::ResourcePointPair,
            IconKind::ResourceBeacon,
            s.card_res_title,
            s.card_res_sub,
            theme::SUCCESS,
        ),
    ];
    for (preset, icon, title, subtitle, tint) in prefabs {
        if visual_studio_card(ui, icon, title, subtitle, tint, false).clicked() {
            actions.push(UiAction::InsertPreset(preset));
        }
    }
    if visual_studio_card(
        ui,
        IconKind::TankArch,
        s.card_arch_title,
        s.card_arch_sub,
        theme::ACCENT,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::OpenArchShapesPopover);
    }

    if state.show_build_prefabs || !session.selection().is_empty() {
        ui.add_space(5.0);
        crate::gui::instance_prefab_ui::draw_user_prefabs_section(ui, state, session, actions);
    }

    // What gets placed next only matters while a placing tool is in hand.
    if !matches!(state.tool, ToolKind::Block | ToolKind::Entity) {
        return;
    }
    let de = state.lang == crate::gui::i18n::Lang::De;
    ui.add_space(5.0);
    dock_eyebrow(ui, s.sec_palette);
    ui.add_space(2.0);
    let mat_short = short_basename(&state.active_material, 18);
    let prop_base = state
        .active_prop_model
        .strip_suffix(".mdl")
        .or_else(|| state.active_prop_model.strip_suffix(".MDL"))
        .unwrap_or(&state.active_prop_model);
    let prop_short = short_basename(prop_base, 18);
    let cls_short = short_basename(&state.active_entity_class, 18);

    let active_mat_full = state.active_material.clone();
    let active_prop_full = state.active_prop_model.clone();
    let active_cls_full = state.active_entity_class.clone();
    recessed_well_frame(0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 0.0;
        let mat_tip = if de {
            format!("Aktives Material: {active_mat_full}\nKlick öffnet den Material-Browser (B).")
        } else {
            format!("Active material: {active_mat_full}\nClick to open the Material Browser (B).")
        };
        if palette_well_row(ui, s.palette_texture, &mat_short, theme::WARN, true)
            .on_hover_text(mat_tip)
            .clicked()
        {
            state.activate_tool(ToolKind::Block);
        }
        let prop_tip = if de {
            format!("Aktives 3D-Modell: {active_prop_full}\nKlick öffnet den Modell-Browser (E).")
        } else {
            format!("Active 3D prop: {active_prop_full}\nClick to open the Prop Browser (E).")
        };
        if palette_well_row(ui, "Prop (.mdl)", &prop_short, theme::SUCCESS, true)
            .on_hover_text(prop_tip)
            .clicked()
        {
            state.placement_kind = PlacementKind::Props;
            state.activate_tool(ToolKind::Entity);
        }
        let cls_tip = if de {
            format!("Aktive Objektart: {active_cls_full}\nKlick öffnet den Objekt-Browser (E).")
        } else {
            format!("Active entity class: {active_cls_full}\nClick to open the Entity Browser (E).")
        };
        if palette_well_row(ui, s.palette_entity, &cls_short, theme::ACCENT, false)
            .on_hover_text(cls_tip)
            .clicked()
        {
            state.placement_kind = PlacementKind::Entities;
            state.activate_tool(ToolKind::Entity);
        }
    });
}

pub(crate) fn dock_eyebrow(ui: &mut Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .size(9.5)
            .color(theme::TEXT_SUBTLE)
            .strong(),
    );
}

pub(crate) fn visual_studio_card(
    ui: &mut Ui,
    icon: IconKind,
    title: &str,
    subtitle: &str,
    tint: Color32,
    hero: bool,
) -> egui::Response {
    let w = ui.available_width();
    let h = if hero { 40.0 } else { 37.0 };
    let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, title));

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if resp.hovered() {
            (theme::SURFACE_HOVER, tint)
        } else if hero {
            (theme::PLAY_BG, theme::PLAY_BORDER)
        } else {
            (
                Color32::from_rgb(0x1B, 0x1E, 0x25),
                Color32::from_rgb(0x27, 0x2C, 0x36),
            )
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );

        let badge =
            Rect::from_center_size(pos2(rect.left() + 21.0, rect.center().y), vec2(26.0, 26.0));
        let badge_bg = Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), 0x24);
        let badge_border = Color32::from_rgba_unmultiplied(tint.r(), tint.g(), tint.b(), 0x62);
        p.rect(
            badge,
            CornerRadius::same(6),
            badge_bg,
            Stroke::new(1.0, badge_border),
            StrokeKind::Inside,
        );
        paint_icon(p, badge.shrink(5.0), icon, tint);

        let max_w = (rect.width() - 52.0).max(60.0);
        let t_font = FontId::proportional(11.5);
        let s_font = FontId::proportional(10.0);
        p.text(
            pos2(rect.left() + 42.0, rect.top() + 12.5),
            Align2::LEFT_CENTER,
            truncate_to_width(p, title, &t_font, max_w),
            t_font,
            theme::TEXT_TITLE,
        );
        p.text(
            pos2(rect.left() + 42.0, rect.bottom() - 11.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, subtitle, &s_font, max_w),
            s_font,
            theme::TEXT_MUTED,
        );
    }
    if let Some(tip) =
        crate::gui::help_tips::control_help_tooltip(title, crate::gui::help_tips::ui_help_lang(ui))
    {
        resp.on_hover_text(tip)
    } else if subtitle.is_empty() {
        resp.on_hover_text(title)
    } else {
        resp.on_hover_text(format!("{title}\n{subtitle}"))
    }
}

fn palette_well_row(
    ui: &mut Ui,
    key: &str,
    val: &str,
    dot_col: Color32,
    divider: bool,
) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 24.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, key));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(rect, CornerRadius::ZERO, ROW_HOVER);
        }
        if divider {
            p.line_segment(
                [
                    pos2(rect.left() + 8.0, rect.bottom() - 0.5),
                    pos2(rect.right() - 8.0, rect.bottom() - 0.5),
                ],
                Stroke::new(1.0, ROW_DIVIDER),
            );
        }
        p.circle_filled(pos2(rect.left() + 11.0, rect.center().y), 3.0, dot_col);
        p.text(
            pos2(rect.left() + 20.0, rect.center().y),
            Align2::LEFT_CENTER,
            key,
            FontId::proportional(11.0),
            if resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT_MUTED
            },
        );
        let val_font = FontId::monospace(10.0);
        let max_val_w = (rect.width() * 0.54).max(64.0);
        p.text(
            pos2(rect.right() - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            truncate_to_width(p, val, &val_font, max_val_w),
            val_font,
            theme::TEXT_TITLE,
        );
    }
    resp
}

fn short_basename(raw: &str, _max_chars: usize) -> String {
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw).trim();
    let lower = base.to_ascii_lowercase();
    lower.strip_prefix("dev_").unwrap_or(&lower).to_owned()
}
