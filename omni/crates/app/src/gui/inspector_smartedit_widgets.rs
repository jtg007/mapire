//! Color (`color255` + brightness) and Angle Compass (`glam`/`libm`, zero std trig)
//! SmartEdit sub-widgets (split from `inspector_smartedit.rs` to stay well under 480 lines).

use egui::{
    Color32, CornerRadius, DragValue, RichText, Role, Sense, Stroke, StrokeKind, Ui, WidgetInfo,
    pos2, vec2,
};
use glam::DVec2;

use crate::gui::chrome::UiAction;
use crate::gui::inspector_42a_state::Inspector42aState;
use crate::gui::inspector_smartedit::commit_props_command;
use crate::gui::theme;

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;

fn target_scope(targets: &[String]) -> String {
    targets.join("\x1f")
}

fn color_state_id(kind: &str, id_salt: &str, scope: &str, prop_key: &str) -> egui::Id {
    egui::Id::NULL.with((kind, id_salt, scope, prop_key))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_color_header(
    ui: &mut Ui,
    id_salt: &str,
    lbl_id: egui::Id,
    prop_key: &str,
    tooltip: &str,
    de: bool,
    buf: &mut String,
    committed_val: &str,
    hint_placeholder: Option<&str>,
    targets: &[String],
    actions: &mut Vec<UiAction>,
) {
    let (r, g, b, _) = parse_color_components(buf);
    let swatch = Color32::from_rgb(r as u8, g as u8, b as u8);
    let (srect, sresp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
    sresp.widget_info(|| WidgetInfo::labeled(Role::Button, true, format!("{prop_key} color")));
    ui.painter().rect(
        srect,
        CornerRadius::same(3),
        swatch,
        Stroke::new(1.0, theme::BORDER_STRONG),
        StrokeKind::Inside,
    );
    let scope = target_scope(targets);
    let open_id = color_state_id("smartedit_col_open", id_salt, &scope, prop_key);
    let sresp = sresp.on_hover_text(if de {
        "Farbfeld: Klick blendet die Hex-Farbeingabe (#RRGGBB) ein oder aus."
    } else {
        "Color swatch: Click to toggle Hex color code input (#RRGGBB)."
    });
    if sresp.clicked() {
        let cur = ui
            .ctx()
            .data(|d| d.get_temp::<bool>(open_id))
            .unwrap_or(false);
        ui.ctx().data_mut(|d| d.insert_temp(open_id, !cur));
    }

    let field_w = ui.available_width().max(48.0);
    let mut te = egui::TextEdit::singleline(buf).desired_width(field_w);
    if let Some(ph) = hint_placeholder {
        te = te.hint_text(ph);
    }
    let resp = ui.add(te).labelled_by(lbl_id);
    let resp = if tooltip.is_empty() {
        resp
    } else {
        resp.on_hover_text(tooltip)
    };
    if resp.lost_focus() && *buf != committed_val {
        actions.push(UiAction::ApplyCommands(vec![commit_props_command(
            targets,
            prop_key,
            buf.clone(),
        )]));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_color_channels(
    ui: &mut Ui,
    id_salt: &str,
    prop_key: &str,
    buf: &mut String,
    committed_val: &str,
    targets: &[String],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let key_l = prop_key.to_ascii_lowercase();
    let (mut r, mut g, mut b, mut intensity) = parse_color_components(buf);
    let has_brightness = matches!(key_l.as_str(), "_light" | "_ambient") || intensity.is_some();
    let mut commit = false;
    let mut changed = false;
    let scope = target_scope(targets);
    let open_id = color_state_id("smartedit_col_open", id_salt, &scope, prop_key);
    let dirty_id = color_state_id("smartedit_col_dirty", id_salt, &scope, prop_key);
    let hex_buf_id = color_state_id("smartedit_col_hex", id_salt, &scope, prop_key);
    let hex_rgb_id = color_state_id("smartedit_col_hex_rgb", id_salt, &scope, prop_key);
    let hex_edit_id = color_state_id("smartedit_col_hex_edit", id_salt, &scope, prop_key);
    let expanded = ui
        .ctx()
        .data(|d| d.get_temp::<bool>(open_id))
        .unwrap_or(false);
    let mut dirty = ui
        .ctx()
        .data(|d| d.get_temp::<bool>(dirty_id))
        .unwrap_or(false);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let channels: [(&str, &mut i32, i32); 3] =
            [("R", &mut r, 255), ("G", &mut g, 255), ("B", &mut b, 255)];
        for (lbl, val, max_v) in channels {
            let lid = ui
                .add(egui::Label::new(
                    RichText::new(lbl)
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT_SUBTLE),
                ))
                .id;
            let resp = ui
                .add_sized(
                    [36.0, 18.0],
                    DragValue::new(val).range(0..=max_v).speed(1.0),
                )
                .labelled_by(lid);
            if resp.changed() {
                changed = true;
            }
            if resp.drag_stopped() || resp.lost_focus() {
                commit = true;
            }
        }
        if has_brightness {
            let mut iv = intensity.unwrap_or(200);
            let lid = ui
                .add(egui::Label::new(
                    RichText::new("I")
                        .monospace()
                        .size(9.5)
                        .color(theme::ACCENT),
                ))
                .on_hover_text(if de {
                    "Helligkeit (0..2000)"
                } else {
                    "Brightness (0..2000)"
                })
                .id;
            let resp = ui
                .add_sized(
                    [42.0, 18.0],
                    DragValue::new(&mut iv).range(0..=2000).speed(5.0),
                )
                .labelled_by(lid);
            intensity = Some(iv);
            if resp.changed() {
                changed = true;
            }
            if resp.drag_stopped() || resp.lost_focus() {
                commit = true;
            }
        }
    });

    if expanded {
        let hex_focused = ui.ctx().memory(|m| m.has_focus(hex_edit_id));
        let last_rgb = ui.ctx().data(|d| d.get_temp::<(i32, i32, i32)>(hex_rgb_id));
        let mut hex = ui
            .ctx()
            .data(|d| d.get_temp::<String>(hex_buf_id))
            .unwrap_or_else(|| format!("#{r:02X}{g:02X}{b:02X}"));
        if !hex_focused && last_rgb != Some((r, g, b)) {
            hex = format!("#{r:02X}{g:02X}{b:02X}");
            ui.ctx().data_mut(|d| d.insert_temp(hex_rgb_id, (r, g, b)));
        }
        ui.horizontal(|ui| {
            let lid = ui
                .add(egui::Label::new(
                    RichText::new("Hex").size(10.0).color(theme::TEXT_MUTED),
                ))
                .id;
            let resp = ui
                .add(
                    egui::TextEdit::singleline(&mut hex)
                        .id(hex_edit_id)
                        .desired_width(88.0),
                )
                .labelled_by(lid);
            if resp.lost_focus()
                && let Some((hr, hg, hb)) = parse_hex_rgb(&hex)
            {
                r = hr;
                g = hg;
                b = hb;
                changed = true;
                commit = true;
                hex = format!("#{r:02X}{g:02X}{b:02X}");
                ui.ctx().data_mut(|d| d.insert_temp(hex_rgb_id, (r, g, b)));
            }
        });
        ui.ctx().data_mut(|d| d.insert_temp(hex_buf_id, hex));
    }

    if changed {
        dirty = true;
    }
    let formatted = format_color_components(r, g, b, intensity);
    if changed || (dirty && formatted != *buf) {
        *buf = formatted.clone();
    }
    if commit && dirty {
        dirty = false;
        if formatted != committed_val {
            *buf = formatted.clone();
            actions.push(UiAction::ApplyCommands(vec![commit_props_command(
                targets, prop_key, formatted,
            )]));
        }
    }
    ui.ctx().data_mut(|d| d.insert_temp(dirty_id, dirty));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_angle_header(
    ui: &mut Ui,
    lbl_id: egui::Id,
    label: &str,
    prop_key: &str,
    tooltip: &str,
    buf: &mut String,
    committed_val: &str,
    hint_placeholder: Option<&str>,
    targets: &[String],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let (mut pitch, mut yaw, roll) = parse_angles(buf);
    let (rect, resp) = ui.allocate_exact_size(vec2(28.0, 28.0), Sense::click_and_drag());
    let compass_lbl = if de {
        format!("{label} Kompass")
    } else {
        format!("{label} Compass")
    };
    resp.widget_info(|| WidgetInfo::labeled(Role::Slider, true, &compass_lbl));
    let resp = resp.on_hover_text(if de {
        "Richtungs-Kompass: Klicken oder ziehen dreht in 15°-Schritten · Strg halten = 1° genau."
    } else {
        "Direction compass: Click or drag to aim in 15° steps · Hold Ctrl for fine 1° aiming."
    });
    let center = rect.center();
    let radius = 12.0;
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.circle(
            center,
            radius,
            theme::SURFACE_INPUT,
            Stroke::new(
                1.0,
                if resp.hovered() {
                    theme::ACCENT
                } else {
                    theme::BORDER_STRONG
                },
            ),
        );
        for deg in [0.0, 90.0, 180.0, 270.0] {
            let dir = DVec2::from_angle(deg * DEG_TO_RAD);
            let outer = pos2(
                center.x + dir.x as f32 * radius,
                center.y - dir.y as f32 * radius,
            );
            let inner = pos2(
                center.x + dir.x as f32 * (radius - 3.5),
                center.y - dir.y as f32 * (radius - 3.5),
            );
            p.line_segment([inner, outer], Stroke::new(1.0, theme::TEXT_SUBTLE));
        }
        let needle = DVec2::from_angle(yaw * DEG_TO_RAD);
        let tip = pos2(
            center.x + needle.x as f32 * (radius - 2.0),
            center.y - needle.y as f32 * (radius - 2.0),
        );
        p.line_segment([center, tip], Stroke::new(1.8, theme::ACCENT));
        p.circle_filled(tip, 2.2, theme::ACCENT_HOVER);
    }

    if (resp.dragged() || resp.clicked())
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let v = DVec2::new(f64::from(pos.x - center.x), -f64::from(pos.y - center.y));
        if v.length_squared() > 4.0 {
            let mut deg = v.to_angle() * RAD_TO_DEG;
            if deg < 0.0 {
                deg += 360.0;
            }
            let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
            yaw = if ctrl {
                (deg.round() % 360.0 + 360.0) % 360.0
            } else {
                (((deg / 15.0).round() * 15.0) % 360.0 + 360.0) % 360.0
            };
            if !pitch.is_finite() {
                pitch = 0.0;
            }
            *buf = format_angles(pitch, yaw, roll);
        }
    }
    if (resp.drag_stopped() || (resp.clicked() && !resp.dragged())) && *buf != committed_val {
        actions.push(UiAction::ApplyCommands(vec![commit_props_command(
            targets,
            prop_key,
            buf.clone(),
        )]));
    }

    let field_w = ui.available_width().max(48.0);
    let mut te = egui::TextEdit::singleline(buf).desired_width(field_w);
    if let Some(ph) = hint_placeholder {
        te = te.hint_text(ph);
    }
    let t_resp = ui.add(te).labelled_by(lbl_id);
    let t_resp = if tooltip.is_empty() {
        t_resp
    } else {
        t_resp.on_hover_text(tooltip)
    };
    if t_resp.lost_focus() && *buf != committed_val {
        actions.push(UiAction::ApplyCommands(vec![commit_props_command(
            targets,
            prop_key,
            buf.clone(),
        )]));
    }
}

pub(crate) fn draw_angle_pitch_chips(
    ui: &mut Ui,
    prop_key: &str,
    buf: &mut String,
    committed_val: &str,
    targets: &[String],
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    ui.horizontal(|ui| {
        ui.add_space(4.0);
        for (lbl, val, tip) in [
            (
                if de { "Hoch" } else { "Up" },
                "-90 0 0",
                if de {
                    "Senkrecht nach oben richten (-90 0 0) — z. B. für Hubtore oder Bodenstrahler."
                } else {
                    "Aim/move straight up (-90 0 0) — e.g. vertical blast doors or uplights."
                },
            ),
            (
                if de { "Runter" } else { "Down" },
                "90 0 0",
                if de {
                    "Senkrecht nach unten richten (90 0 0) — z. B. für Deckenstrahler oder Senktore."
                } else {
                    "Aim/move straight down (90 0 0) — e.g. ceiling spotlights or drop gates."
                },
            ),
        ] {
            if ui.small_button(lbl).on_hover_text(tip).clicked()
                && (*buf != val || committed_val != val)
            {
                *buf = val.to_owned();
                if committed_val != val {
                    actions.push(UiAction::ApplyCommands(vec![commit_props_command(
                        targets,
                        prop_key,
                        val.to_owned(),
                    )]));
                }
            }
        }
    });
}

fn parse_color_components(raw: &str) -> (i32, i32, i32, Option<i32>) {
    let vals: Vec<i32> = raw
        .split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok().map(|v| v.round() as i32))
        .collect();
    let r = vals.first().copied().unwrap_or(255).clamp(0, 255);
    let g = vals.get(1).copied().unwrap_or(255).clamp(0, 255);
    let b = vals.get(2).copied().unwrap_or(255).clamp(0, 255);
    let intensity = vals.get(3).copied().map(|i| i.clamp(0, 2000));
    (r, g, b, intensity)
}

fn format_color_components(r: i32, g: i32, b: i32, intensity: Option<i32>) -> String {
    match intensity {
        Some(i) => format!("{r} {g} {b} {i}"),
        None => format!("{r} {g} {b}"),
    }
}

fn parse_hex_rgb(raw: &str) -> Option<(i32, i32, i32)> {
    let s = raw.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let r = i32::from(u8::from_str_radix(&s[0..2], 16).ok()?);
    let g = i32::from(u8::from_str_radix(&s[2..4], 16).ok()?);
    let b = i32::from(u8::from_str_radix(&s[4..6], 16).ok()?);
    Some((r, g, b))
}

fn parse_angles(raw: &str) -> (f64, f64, f64) {
    let vals: Vec<f64> = raw
        .split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .collect();
    (
        vals.first().copied().unwrap_or(0.0),
        vals.get(1).copied().unwrap_or(0.0),
        vals.get(2).copied().unwrap_or(0.0),
    )
}

fn format_angles(p: f64, y: f64, r: f64) -> String {
    format!("{} {} {}", clean_num(p), clean_num(y), clean_num(r))
}

fn clean_num(v: f64) -> i64 {
    if v.is_finite() { v.round() as i64 } else { 0 }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_targetname_controls(
    ui: &mut Ui,
    id_salt: &str,
    label: &str,
    prop_key: &str,
    buf: &mut String,
    committed_val: &str,
    targets: &[String],
    targetnames: &[String],
    i42a: &Inspector42aState,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let list_label = if de {
        format!("{label} Liste")
    } else {
        format!("{label} list")
    };
    let active = i42a.pipette_matches(targets, prop_key);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let combo = egui::ComboBox::from_id_salt(("smartedit_tn", id_salt, prop_key))
            .width(26.0)
            .selected_text("v")
            .show_ui(ui, |ui| {
                let q = buf.trim().to_ascii_lowercase();
                let exact_match =
                    !q.is_empty() && targetnames.iter().any(|t| t.eq_ignore_ascii_case(&q));
                let filtered: Vec<&String> = if q.is_empty() || exact_match {
                    targetnames.iter().collect()
                } else {
                    let matches: Vec<&String> = targetnames
                        .iter()
                        .filter(|t| t.to_ascii_lowercase().contains(&q))
                        .collect();
                    if matches.is_empty() {
                        targetnames.iter().collect()
                    } else {
                        matches
                    }
                };
                if filtered.is_empty() {
                    ui.label(RichText::new("-").color(theme::TEXT_SUBTLE));
                }
                for tn in filtered {
                    if ui.selectable_label(*buf == *tn, tn).clicked() {
                        *buf = tn.clone();
                        if *buf != committed_val {
                            actions.push(UiAction::ApplyCommands(vec![commit_props_command(
                                targets,
                                prop_key,
                                buf.clone(),
                            )]));
                        }
                    }
                }
            });
        combo
            .response
            .widget_info(|| WidgetInfo::labeled(Role::ComboBox, true, &list_label));
        combo.response.on_hover_text(if de {
            "Aus vorhandenen benannten Objekten in dieser Karte auswählen."
        } else {
            "Pick from existing named objects in this map."
        });

        let btn = egui::Button::new(RichText::new("Pipette").size(10.0).color(if active {
            theme::PLAY_TEXT
        } else {
            theme::TEXT
        }))
        .fill(if active {
            theme::PLAY_BG
        } else {
            theme::SURFACE_INPUT
        })
        .stroke(Stroke::new(
            1.0,
            if active {
                theme::ACCENT
            } else {
                theme::BORDER_INPUT
            },
        ));
        let pip_tip = if de {
            "3D-Pipette: Klicke ein Objekt direkt im 3D-Fenster an, um seinen Namen automatisch einzutragen (Esc bricht ab)."
        } else {
            "3D Eyedropper: Click an object directly in the 3D view to fill in its name automatically (Esc cancels)."
        };
        if ui.add(btn).on_hover_text(pip_tip).clicked() {
            actions.push(UiAction::StartTargetnamePipette {
                targets: targets.to_vec(),
                key: prop_key.to_owned(),
            });
        }
    });
    if active {
        let hint = if de {
            "Entity in 3D anklicken für Zielnamen (Esc abbricht)"
        } else {
            "Click entity in 3D to pick targetname (Esc cancels)"
        };
        ui.label(RichText::new(hint).size(10.0).color(theme::ACCENT));
    }
}
