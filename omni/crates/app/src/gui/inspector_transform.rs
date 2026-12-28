//! Progressive Disclosure Transform Strip & unfolded XYZ Drawer for the Right Context Inspector.

use egui::{
    Align, Align2, Button, Color32, CornerRadius, DragValue, FontId, Layout, Rect, RichText, Role,
    Sense, Stroke, StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use glam::DVec3;
use omni_session::Command;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::icons::{IconKind, paint_icon, paint_pill};
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Progressive Disclosure Transform Strip (`~34px` collapsed) that unfolds on 1 click into the
/// full interactive Transform Drawer (scrubbable `X / Y / Z` via `Command::Move`, `Rotate 90°`,
/// `Focus`, `Duplicate`, `Delete`).
#[allow(clippy::too_many_arguments)]
pub fn draw_progressive_transform_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    s: &UiStrings,
    target_id: &str,
    extra_move_ids: &[String],
    pos: DVec3,
    size: Option<DVec3>,
    rot: Option<DVec3>,
    is_brush_entity: bool,
    actions: &mut Vec<UiAction>,
) {
    let right_tag = if let Some(sz) = size {
        Some(format!(
            "{}×{}×{} HU",
            format_num(sz.x),
            format_num(sz.y),
            format_num(sz.z)
        ))
    } else {
        rot.map(|r| {
            format!(
                "{}°, {}°, {}°",
                format_num(r.x),
                format_num(r.y),
                format_num(r.z)
            )
        })
    };

    theme::studio_accordion_frame().show(ui, |ui| {
        let w = ui.available_width();
        let (rect, resp) = ui.allocate_exact_size(vec2(w, 22.0), Sense::click());
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, s.inspector_transform_btn));
        if resp.clicked() {
            state.inspector_open_transform = !state.inspector_open_transform;
            state.inspector_draft_pos = pos.to_array();
        }

        if ui.is_rect_visible(rect) {
            let p = ui.painter();
            if resp.hovered() {
                p.rect_filled(rect.expand(3.0), theme::RADIUS_SM, theme::SURFACE_HOVER);
            }
            let icon = if state.inspector_open_transform {
                IconKind::ChevronDown
            } else {
                IconKind::ChevronRight
            };
            paint_icon(
                p,
                Rect::from_center_size(pos2(rect.left() + 6.0, rect.center().y), vec2(12.0, 12.0)),
                icon,
                theme::TEXT_MUTED,
            );

            // Compact inline color-coded X / Y / Z readout
            let mut cx = rect.left() + 18.0;
            let cy = rect.center().y;
            for (axis, val, col) in [
                ("X", pos.x, theme::AXIS_X),
                ("Y", pos.y, theme::AXIS_Y),
                ("Z", pos.z, theme::AXIS_Z),
            ] {
                let ax_g = p.layout_no_wrap(axis.to_owned(), FontId::monospace(10.0), col);
                p.galley(pos2(cx, cy - ax_g.size().y * 0.5), ax_g.clone(), col);
                cx += ax_g.size().x + 2.5;

                let val_g = p.layout_no_wrap(format_num(val), FontId::monospace(11.0), theme::TEXT);
                p.galley(
                    pos2(cx, cy - val_g.size().y * 0.5),
                    val_g.clone(),
                    theme::TEXT_TITLE,
                );
                cx += val_g.size().x + 7.5;
            }

            if let Some(tag) = &right_tag {
                paint_pill(
                    p,
                    pos2(rect.right(), cy),
                    tag,
                    theme::SURFACE_INPUT,
                    theme::BORDER_INPUT,
                    theme::TEXT_MUTED,
                );
            }
        }
        resp.on_hover_text(s.inspector_transform_hint);

        if state.inspector_open_transform {
            ui.add_space(6.0);
            ui.separator();
            ui.add_space(5.0);
            draw_unfolded_transform_drawer(
                ui,
                state,
                s,
                target_id,
                extra_move_ids,
                pos,
                size,
                rot,
                is_brush_entity,
                actions,
            );
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn draw_unfolded_transform_drawer(
    ui: &mut Ui,
    state: &mut EditorUiState,
    s: &UiStrings,
    target_id: &str,
    extra_move_ids: &[String],
    pos: DVec3,
    size: Option<DVec3>,
    rot: Option<DVec3>,
    is_brush_entity: bool,
    actions: &mut Vec<UiAction>,
) {
    let pointer_busy = ui.ctx().egui_is_using_pointer();
    let step = (state.grid_size.max(1) as f64).min(16.0);
    let mut should_commit = false;

    let pos_tip = match state.lang {
        Lang::De => {
            "Mittelpunkt (X / Y / Z) in Einheiten (16 HU ~ 40 cm). Ziehen oder Zahl eintippen."
        }
        Lang::En => {
            "World center (X / Y / Z) in units (16 HU ~ 40 cm). Drag or type an exact coordinate."
        }
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(RichText::new("Pos").size(11.0).color(theme::TEXT_MUTED))
            .on_hover_text(pos_tip);
        for (idx, (axis, col)) in [
            ("X", theme::AXIS_X),
            ("Y", theme::AXIS_Y),
            ("Z", theme::AXIS_Z),
        ]
        .into_iter()
        .enumerate()
        {
            let ax_lbl = ui.label(RichText::new(axis).monospace().size(10.5).color(col));
            let resp = ui
                .add(
                    DragValue::new(&mut state.inspector_draft_pos[idx])
                        .speed(step)
                        .max_decimals(1)
                        .range(-65536.0..=65536.0),
                )
                .labelled_by(ax_lbl.id)
                .on_hover_text(pos_tip);
            let typed_commit = resp.changed() && !resp.dragged() && !pointer_busy;
            if resp.drag_stopped() || typed_commit {
                should_commit = true;
            }
        }
    });

    if should_commit {
        let next = DVec3::from_array(state.inspector_draft_pos);
        let delta = next - pos;
        if delta.length_squared() > 1e-6 {
            let mut cmds = vec![Command::Move {
                target: target_id.to_owned(),
                delta: Some(delta.to_array()),
                to: None,
                texture_lock: false,
            }];
            for extra in extra_move_ids {
                cmds.push(Command::Move {
                    target: extra.clone(),
                    delta: Some(delta.to_array()),
                    to: None,
                    texture_lock: false,
                });
            }
            actions.push(UiAction::ApplyCommands(cmds));
        }
    }

    if let Some(sz) = size {
        ui.add_space(3.0);
        let (ax_w, ax_d, ax_h) = match state.lang {
            Lang::De => ("B", "T", "H"),
            Lang::En => ("W", "D", "H"),
        };
        draw_readonly_xyz_chips(
            ui,
            s.inspector_size_label,
            [
                (ax_w, sz.x, theme::AXIS_X),
                (ax_d, sz.y, theme::AXIS_Y),
                (ax_h, sz.z, theme::AXIS_Z),
            ],
            "",
        );
    } else if let Some(r) = rot {
        ui.add_space(3.0);
        let rot_lbl = match state.lang {
            Lang::De => "Dreh",
            Lang::En => "Rot",
        };
        draw_readonly_xyz_chips(
            ui,
            rot_lbl,
            [
                ("P", r.x, theme::AXIS_X),
                ("Y", r.y, theme::AXIS_Y),
                ("R", r.z, theme::AXIS_Z),
            ],
            "°",
        );
    }

    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let btn_w = ((ui.available_width() - 12.0) / 4.0).floor().max(48.0);
        if studio_mini_btn(ui, btn_w, s.inspector_rot_90, false).clicked() {
            actions.push(UiAction::RotateSelection90);
        }
        if studio_mini_btn(ui, btn_w, s.inspector_focus, false).clicked() {
            actions.push(UiAction::FrameSelection);
        }
        if studio_mini_btn(ui, btn_w, s.inspector_dup, false).clicked() {
            actions.push(UiAction::DuplicateSelection);
        }
        if studio_mini_btn(ui, btn_w, s.inspector_del, true).clicked() {
            actions.push(UiAction::DeleteSelection);
        }
    });
    if is_brush_entity {
        let de = state.lang == Lang::De;
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let b_w = ((ui.available_width() - 8.0) / 3.0).floor().max(64.0);
            if studio_mini_btn(ui, b_w, if de { "Zur Welt" } else { "To World" }, false).clicked() {
                actions.push(UiAction::MoveToWorld);
            }
            if studio_mini_btn(ui, b_w, if de { "An Entity" } else { "Tie" }, false).clicked() {
                actions.push(UiAction::OpenTieToEntity);
            }
            if studio_mini_btn(
                ui,
                b_w,
                if de { "Origin Mitte" } else { "Center Origin" },
                false,
            )
            .clicked()
            {
                actions.push(UiAction::CenterSelectionOrigins);
            }
        });
    }
}

pub(crate) fn studio_mini_btn(
    ui: &mut Ui,
    width: f32,
    label: &str,
    danger: bool,
) -> egui::Response {
    let fg = if danger {
        theme::ERROR_TEXT
    } else {
        theme::TEXT
    };
    let border = if danger {
        theme::ERROR_BORDER
    } else {
        theme::BORDER_INPUT
    };
    let resp = ui.add(
        Button::new(RichText::new(label).size(11.0).color(fg))
            .fill(theme::SURFACE_INPUT)
            .stroke(Stroke::new(1.0, border))
            .min_size(vec2(width, 24.0)),
    );
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

fn draw_readonly_xyz_chips(
    ui: &mut Ui,
    label: &str,
    vals: [(&str, f64, Color32); 3],
    suffix: &str,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.allocate_ui_with_layout(
            vec2(40.0, 22.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                ui.label(RichText::new(label).size(11.0).color(theme::TEXT_MUTED));
            },
        );
        let chip_w = ((ui.available_width() - 8.0) / 3.0).floor().max(50.0);
        for (axis, val, color) in vals {
            let (rect, _) = ui.allocate_exact_size(vec2(chip_w, 22.0), Sense::hover());
            let p = ui.painter();
            p.rect(
                rect,
                theme::RADIUS_SM,
                theme::SURFACE_INPUT,
                Stroke::new(1.0, theme::BORDER_INPUT),
                StrokeKind::Inside,
            );
            let stripe = Rect::from_min_max(
                pos2(rect.left() + 1.0, rect.top() + 3.0),
                pos2(rect.left() + 3.5, rect.bottom() - 3.0),
            );
            p.rect_filled(stripe, CornerRadius::same(1), color);
            p.text(
                pos2(rect.left() + 7.5, rect.center().y),
                Align2::LEFT_CENTER,
                axis,
                FontId::monospace(10.0),
                color,
            );
            p.text(
                pos2(rect.right() - 5.5, rect.center().y),
                Align2::RIGHT_CENTER,
                format!("{}{suffix}", format_num(val)),
                FontId::monospace(10.5),
                theme::TEXT_TITLE,
            );
        }
    });
}

fn format_num(v: f64) -> String {
    if (v - v.round()).abs() < 0.05 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v:.1}")
    }
}
