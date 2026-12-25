use crate::gui::icons::{IconKind, paint_icon, paint_pill};
pub use crate::gui::inspector_transform::draw_progressive_transform_card;
use crate::gui::theme;
use egui::{
    Align, Align2, Color32, FontId, Layout, Rect, RichText, Role, Sense, Ui, WidgetInfo, pos2, vec2,
};
use glam::DVec3;
use omni_session::{Aabb, Entity};

const LABEL_COL_W: f32 = 118.0;

pub fn draw_identity_card(
    ui: &mut Ui,
    title: &str,
    badge: &str,
    badge_colors: (Color32, Color32, Color32),
    id: &str,
    sub_chip: &str,
    description: Option<&str>,
) {
    theme::studio_card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(title)
                    .size(14.5)
                    .color(theme::TEXT_TITLE)
                    .strong(),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let (rect, _) = ui.allocate_exact_size(vec2(58.0, 20.0), Sense::hover());
                paint_pill(
                    ui.painter(),
                    pos2(rect.right(), rect.center().y),
                    badge,
                    badge_colors.0,
                    badge_colors.1,
                    badge_colors.2,
                );
            });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            theme::recessed_frame().show(ui, |ui| {
                ui.label(
                    RichText::new(sub_chip)
                        .monospace()
                        .size(11.0)
                        .color(theme::ACCENT),
                );
            });
            ui.label(
                RichText::new(format!("#{id}"))
                    .monospace()
                    .size(11.0)
                    .color(theme::TEXT_SUBTLE),
            );
        });
        if let Some(desc) = description {
            ui.add_space(4.0);
            ui.label(RichText::new(desc).size(11.0).color(theme::TEXT_MUTED));
        }
    });
}

pub fn draw_card_eyebrow(ui: &mut Ui, title: &str, tag: &str) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(title)
                .size(10.0)
                .color(theme::TEXT_SUBTLE)
                .strong(),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(tag)
                    .monospace()
                    .size(10.0)
                    .color(theme::TEXT_SUBTLE),
            );
        });
    });
}

pub fn draw_labeled_row<F: FnOnce(&mut Ui, egui::Id)>(ui: &mut Ui, label: &str, widget: F) {
    ui.horizontal(|ui| {
        let lbl_id = ui
            .allocate_ui_with_layout(
                vec2(LABEL_COL_W, 24.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.set_min_width(LABEL_COL_W);
                    ui.add(egui::Label::new(
                        RichText::new(label).size(11.5).color(theme::TEXT_MUTED),
                    ))
                    .id
                },
            )
            .inner;
        widget(ui, lbl_id);
    });
}

pub fn draw_accordion_card<F: FnOnce(&mut Ui)>(
    ui: &mut Ui,
    title: &str,
    subtitle: &str,
    badge: &str,
    badge_colors: (Color32, Color32, Color32),
    open: &mut bool,
    body: F,
) {
    theme::studio_accordion_frame().show(ui, |ui| {
        let w = ui.available_width();
        let (rect, resp) = ui.allocate_exact_size(vec2(w, 34.0), Sense::click());
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, title));
        if resp.clicked() {
            *open = !*open;
        }
        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            if resp.hovered() {
                p.rect_filled(rect.expand(3.0), theme::RADIUS_SM, theme::SURFACE_HOVER);
            }
            let icon = if *open {
                IconKind::ChevronDown
            } else {
                IconKind::ChevronRight
            };
            paint_icon(
                p,
                Rect::from_center_size(
                    pos2(rect.left() + 7.0, rect.top() + 10.0),
                    vec2(12.0, 12.0),
                ),
                icon,
                theme::TEXT_MUTED,
            );
            p.text(
                pos2(rect.left() + 19.0, rect.top() + 10.0),
                Align2::LEFT_CENTER,
                title,
                FontId::proportional(12.0),
                theme::TEXT_TITLE,
            );
            p.text(
                pos2(rect.left() + 19.0, rect.top() + 26.0),
                Align2::LEFT_CENTER,
                subtitle,
                FontId::proportional(10.5),
                theme::TEXT_SUBTLE,
            );
            paint_pill(
                p,
                pos2(rect.right(), rect.top() + 11.0),
                badge,
                badge_colors.0,
                badge_colors.1,
                badge_colors.2,
            );
        }
        if *open {
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
            body(ui);
        }
    });
}

pub fn entity_center(entity: &Entity) -> DVec3 {
    if let Some(origin) = entity.origin() {
        return origin;
    }
    entity_aabb(entity)
        .map(|b| (b.min + b.max) * 0.5)
        .unwrap_or(DVec3::ZERO)
}

pub fn entity_size(entity: &Entity) -> Option<DVec3> {
    entity_aabb(entity).map(|b| b.max - b.min)
}

fn entity_aabb(entity: &Entity) -> Option<Aabb> {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for blk in &entity.blocks {
        if let Ok(b) = blk.bounds() {
            min = min.min(b.min);
            max = max.max(b.max);
            any = true;
        }
    }
    any.then_some(Aabb { min, max })
}

pub fn parse_vec3_prop(entity: &Entity, key: &str) -> Option<DVec3> {
    let raw = entity.properties.get(key)?;
    let mut it = raw.split_whitespace();
    let x: f64 = it.next()?.parse().ok()?;
    let y: f64 = it.next()?.parse().ok()?;
    let z: f64 = it.next()?.parse().ok()?;
    Some(DVec3::new(x, y, z))
}
