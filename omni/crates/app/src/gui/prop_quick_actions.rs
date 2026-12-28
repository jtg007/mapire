//! Contextual Inspector Quick-Actions ("Schnell-Einstellungen") for ALL props and key Empires
//! gameplay objects:
//! - Any `prop_*` / `emp_resource_point_prop`: 1-click collision (`Fest | Box | Durch`),
//!   fade distance (`Immer | Nah | Mittel | Weit`), shadows, foliage VRAD flags, and skin stepper.
//! - Capture Flags (`emp_cap_point`, `emp_cap_model`, or `flagpole` props) via
//!   [`prop_quick_actions_flag`](crate::gui::prop_quick_actions_flag).
//! - `emp_resource_point` & `light`/`light_spot`: instant rate/color/brightness quick-chips.

use std::collections::BTreeMap;

use egui::{Color32, CornerRadius, RichText, Stroke, Ui, vec2};
use omni_session::{Command, Entity, FOLIAGE_VRAD_FLAGS, Session, is_foliage_model};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::inspector_cards::draw_card_eyebrow;
use crate::gui::prop_quick_actions_flag::draw_flag_quick_card;
pub(crate) use crate::gui::prop_quick_actions_flag::next_capture_point_number;
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT};
use crate::gui::theme;

/// Renders the contextual `"Schnell-Einstellungen"` card in the Entity Inspector.
pub(crate) fn draw_entity_quick_actions_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let cls = entity.classname.to_ascii_lowercase();
    let model = prop_ci(entity, "model").unwrap_or("").to_ascii_lowercase();
    let is_flag_prop = cls == "emp_cap_model" || model.contains("flagpole");

    if cls == "emp_cap_point" || is_flag_prop {
        draw_flag_quick_card(ui, state, session, entity, actions);
    }
    if cls.starts_with("prop_") || cls == "emp_resource_point_prop" {
        draw_prop_quick_card(ui, state, session, entity, actions);
    } else if cls == "emp_resource_point" {
        draw_resource_point_quick_card(ui, state.lang, entity, actions);
    } else if cls == "light" || cls == "light_spot" {
        draw_light_quick_card(ui, state.lang, entity, actions);
    }
}

fn draw_prop_quick_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let model = prop_ci(entity, "model").unwrap_or("");
    let is_foliage = is_foliage_model(model);
    let solid = prop_ci(entity, "solid").unwrap_or("6");
    let fade_max: f64 = prop_ci(entity, "fademaxdist")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    let fade_tag = if fade_max <= 0.0 {
        "always"
    } else if fade_max <= 5500.0 {
        "near"
    } else if fade_max <= 10500.0 {
        "mid"
    } else {
        "far"
    };
    let shadows_off = prop_ci(entity, "disableshadows") == Some("1");
    let vrad_ok = prop_ci(entity, "disableselfshadowing") == Some("1")
        && prop_ci(entity, "ignorenormals") == Some("1");

    theme::studio_card_frame().show(ui, |ui| {
        draw_card_eyebrow(
            ui,
            if de {
                "SCHNELL-EINSTELLUNGEN"
            } else {
                "QUICK SETTINGS"
            },
            "PROP",
        );
        ui.add_space(5.0);
        ui.spacing_mut().item_spacing.y = 5.0;

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.label(
                RichText::new(if de { "Kollision:" } else { "Solid:" })
                    .size(10.5)
                    .color(theme::TEXT_MUTED),
            );
            let box_tip = if de {
                "Box-Kollision (solid = 2): Einfacher rechteckiger Kollisions-Kasten rund um das Modell."
            } else {
                "Bounding-box collision (solid = 2): Simple rectangular collision box around the prop."
            };
            for (txt, val, tip) in [
                (if de { "Fest" } else { "Solid" }, "6", None),
                ("Box", "2", Some(box_tip)),
                (if de { "Durch" } else { "Pass" }, "0", None),
            ] {
                if quick_chip_tip(ui, txt, solid == val, tip) {
                    actions.push(UiAction::ApplyCommands(vec![Command::Set {
                        target: entity.id.clone(),
                        properties: BTreeMap::from([("solid".to_owned(), val.to_owned())]),
                        remove: Vec::new(),
                    }]));
                }
            }
        });

        quick_chip_row(
            ui,
            if de { "Sicht:" } else { "Fade:" },
            &[
                (if de { "Immer" } else { "Always" }, "always"),
                (if de { "Nah" } else { "Near" }, "near"),
                (if de { "Mittel" } else { "Mid" }, "mid"),
                (if de { "Weit" } else { "Far" }, "far"),
            ],
            fade_tag,
            |val| {
                let (mn, mx) = match val {
                    "near" => ("3000", "4500"),
                    "mid" => ("6500", "9500"),
                    "far" => ("11000", "15500"),
                    _ => ("-1", "0"),
                };
                actions.push(UiAction::ApplyCommands(vec![Command::Set {
                    target: entity.id.clone(),
                    properties: BTreeMap::from([
                        ("fademindist".to_owned(), mn.to_owned()),
                        ("fademaxdist".to_owned(), mx.to_owned()),
                    ]),
                    remove: Vec::new(),
                }]));
            },
        );

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            let sh_lbl = if de {
                if shadows_off {
                    "Schatten: Aus"
                } else {
                    "Schatten: An"
                }
            } else if shadows_off {
                "Shadows: Off"
            } else {
                "Shadows: On"
            };
            if quick_chip(ui, sh_lbl, !shadows_off) {
                actions.push(UiAction::ApplyCommands(vec![Command::Set {
                    target: entity.id.clone(),
                    properties: BTreeMap::from([(
                        "disableshadows".to_owned(),
                        if shadows_off { "0" } else { "1" }.to_owned(),
                    )]),
                    remove: Vec::new(),
                }]));
            }

            if is_foliage {
                let lbl = if de {
                    if vrad_ok {
                        "Laub-VRAD OK"
                    } else {
                        "Laub-VRAD setzen"
                    }
                } else if vrad_ok {
                    "Foliage VRAD OK"
                } else {
                    "Fix Foliage VRAD"
                };
                if quick_chip(ui, lbl, vrad_ok) && !vrad_ok {
                    let mut props = BTreeMap::new();
                    for (k, v) in FOLIAGE_VRAD_FLAGS {
                        props.insert(k.to_owned(), v.to_owned());
                    }
                    actions.push(UiAction::ApplyCommands(vec![Command::Set {
                        target: entity.id.clone(),
                        properties: props,
                        remove: Vec::new(),
                    }]));
                }
            }

            if let Some(hdr) = session.assets().inspect_model(model)
                && hdr.skin_count > 1
            {
                let cur_skin: i32 = prop_ci(entity, "skin")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                let next_skin =
                    next_allowed_prop_skin(session, model, cur_skin, hdr.skin_count as i32);
                let lbl = format!("Skin {cur_skin}/{}", hdr.skin_count - 1);
                if quick_chip(ui, &lbl, cur_skin > 0) && next_skin != cur_skin {
                    actions.push(UiAction::ApplyCommands(vec![Command::Set {
                        target: entity.id.clone(),
                        properties: BTreeMap::from([("skin".to_owned(), next_skin.to_string())]),
                        remove: Vec::new(),
                    }]));
                }
            }
        });
    });
}

/// Settings that the quick card of a class already offers, so they are not shown twice.
pub(crate) fn fields_on_quick_card(classname: &str) -> &'static [&'static str] {
    if classname.eq_ignore_ascii_case("emp_resource_point") {
        &["Enabled", "ResourcesSecond"]
    } else {
        &[]
    }
}

fn draw_resource_point_quick_card(
    ui: &mut Ui,
    lang: Lang,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let de = lang == Lang::De;
    let enabled = prop_ci(entity, "Enabled").unwrap_or("1");
    let rate = prop_ci(entity, "ResourcesSecond").unwrap_or("2");
    theme::studio_card_frame().show(ui, |ui| {
        draw_card_eyebrow(
            ui,
            if de {
                "ROHSTOFFPUNKT"
            } else {
                "RESOURCE POINT"
            },
            "EMPIRES",
        );
        ui.add_space(5.0);
        ui.spacing_mut().item_spacing.y = 5.0;
        quick_chip_row(
            ui,
            if de { "Status:" } else { "State:" },
            &[
                (if de { "Aktiv" } else { "Active" }, "1"),
                (if de { "Aus" } else { "Off" }, "0"),
            ],
            enabled,
            |val| {
                actions.push(UiAction::ApplyCommands(vec![Command::Set {
                    target: entity.id.clone(),
                    properties: BTreeMap::from([("Enabled".to_owned(), val.to_owned())]),
                    remove: Vec::new(),
                }]));
            },
        );
        let rate_val: f64 = rate.parse().unwrap_or(2.0);
        if let Some(next) = quick_number_chip_row(
            ui,
            ("res_pt_rate", &entity.id),
            if de { "Ress./s:" } else { "Res/s:" },
            &[("1", 1.0), ("2", 2.0), ("3", 3.0), ("5", 5.0)],
            rate_val,
            0.0..=50.0,
            0.5,
            1,
            "",
        ) {
            actions.push(UiAction::ApplyCommands(vec![Command::Set {
                target: entity.id.clone(),
                properties: BTreeMap::from([(
                    "ResourcesSecond".to_owned(),
                    format_clean_num(next),
                )]),
                remove: Vec::new(),
            }]));
        }
    });
}

fn draw_light_quick_card(ui: &mut Ui, lang: Lang, entity: &Entity, actions: &mut Vec<UiAction>) {
    let de = lang == Lang::De;
    let raw = prop_ci(entity, "_light").unwrap_or("255 244 224 400");
    let parts: Vec<&str> = raw.split_whitespace().collect();
    let cur_rgb = if parts.len() >= 3 {
        format!("{} {} {}", parts[0], parts[1], parts[2])
    } else {
        "255 244 224".to_owned()
    };
    let cur_bright = parts.get(3).copied().unwrap_or("400");

    theme::studio_card_frame().show(ui, |ui| {
        draw_card_eyebrow(
            ui,
            if de {
                "LICHT-SCHNELLWAHL"
            } else {
                "LIGHT PRESETS"
            },
            "VRAD",
        );
        ui.add_space(5.0);
        ui.spacing_mut().item_spacing.y = 5.0;
        quick_chip_row(
            ui,
            if de { "Farbe:" } else { "Color:" },
            &[
                ("Warm", "255 196 118"),
                ("Neutral", "255 244 224"),
                (if de { "Kalt" } else { "Cool" }, "208 232 255"),
                ("Alarm", "255 72 48"),
            ],
            &cur_rgb,
            |rgb| {
                actions.push(UiAction::ApplyCommands(vec![Command::Set {
                    target: entity.id.clone(),
                    properties: BTreeMap::from([(
                        "_light".to_owned(),
                        format!("{rgb} {cur_bright}"),
                    )]),
                    remove: Vec::new(),
                }]));
            },
        );
        quick_chip_row(
            ui,
            if de { "Stärke:" } else { "Power:" },
            &[
                ("200", "200"),
                ("400", "400"),
                ("600", "600"),
                ("900", "900"),
            ],
            cur_bright,
            |pwr| {
                actions.push(UiAction::ApplyCommands(vec![Command::Set {
                    target: entity.id.clone(),
                    properties: BTreeMap::from([("_light".to_owned(), format!("{cur_rgb} {pwr}"))]),
                    remove: Vec::new(),
                }]));
            },
        );
    });
}

pub(crate) fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

pub(crate) fn quick_chip_row(
    ui: &mut Ui,
    label: &str,
    items: &[(&str, &str)],
    current: &str,
    mut on_pick: impl FnMut(&str),
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
        for &(txt, val) in items {
            if quick_chip(ui, txt, current == val) {
                on_pick(val);
            }
        }
    });
}

pub(crate) fn format_clean_num(v: f64) -> String {
    let r = (v * 100.0).round() / 100.0;
    if (r - r.round()).abs() < 1e-6 {
        format!("{}", r.round() as i64)
    } else {
        let s = format!("{r:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

/// Renders a labeled row with 1-click numeric preset chips PLUS an editable/scrubbable number
/// input (`DragValue`) so users can either tap a common value or type any custom number.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quick_number_chip_row(
    ui: &mut Ui,
    id_salt: (&str, &str),
    label: &str,
    presets: &[(&str, f64)],
    current: f64,
    range: std::ops::RangeInclusive<f64>,
    speed: f64,
    max_decimals: usize,
    suffix: &str,
) -> Option<f64> {
    let mut chosen: Option<f64> = None;
    let draft_id = ui.make_persistent_id(id_salt);
    let mut draft = ui.data_mut(|d| {
        let entry = d.get_temp_mut_or_insert_with(draft_id, || (current, current));
        if (entry.0 - current).abs() > 1e-4 {
            *entry = (current, current);
        }
        entry.1
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let lbl_resp = ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
        for &(txt, val) in presets {
            if quick_chip(ui, txt, (current - val).abs() < 1e-3) {
                chosen = Some(val);
                draft = val;
            }
        }
        let mut dv = egui::DragValue::new(&mut draft)
            .range(range)
            .speed(speed)
            .max_decimals(max_decimals);
        if !suffix.is_empty() {
            dv = dv.suffix(suffix);
        }
        let resp = ui.add_sized([46.0, 19.0], dv).labelled_by(lbl_resp.id);
        let commit_now = resp.drag_stopped()
            || resp.lost_focus()
            || (resp.changed() && !resp.dragged() && !resp.has_focus());
        if commit_now && (draft - current).abs() > 1e-4 {
            chosen = Some(draft);
        }
    });

    ui.data_mut(|d| {
        let committed = chosen.unwrap_or(current);
        d.insert_temp(draft_id, (committed, draft));
    });
    chosen
}

/// Advances to the next non-banned skin index on `model` (skipping e.g. banned `$ssbump` `skin 0`
/// on `rockcliff_cluster*` per Hard Source Engine Rules).
pub fn next_allowed_prop_skin(
    session: &Session,
    model: &str,
    cur_skin: i32,
    skin_count: i32,
) -> i32 {
    let n = skin_count.max(1);
    let clean_model = model.replace('\\', "/");
    let banned = session.assets().banned_models();
    for step in 1..=n {
        let cand = (cur_skin.rem_euclid(n) + step).rem_euclid(n);
        if banned.check_static_prop(&clean_model, cand).is_none() {
            return cand;
        }
    }
    cur_skin.clamp(0, n - 1)
}

pub(crate) fn quick_chip(ui: &mut Ui, label: &str, active: bool) -> bool {
    quick_chip_tip(ui, label, active, None)
}

pub(crate) fn quick_chip_tip(
    ui: &mut Ui,
    label: &str,
    active: bool,
    override_tip: Option<&str>,
) -> bool {
    let (bg, border, fg) = if active {
        (CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT)
    } else {
        (
            Color32::from_rgb(0x1E, 0x22, 0x2B),
            Color32::from_rgb(0x2B, 0x31, 0x3E),
            theme::TEXT_MUTED,
        )
    };
    let resp = ui.add(
        egui::Button::new(RichText::new(label).size(10.0).color(fg))
            .fill(bg)
            .stroke(Stroke::new(1.0, border))
            .corner_radius(CornerRadius::same(4))
            .min_size(vec2(0.0, 19.0)),
    );
    let resp = if let Some(tip) = override_tip {
        resp.on_hover_text(tip)
    } else {
        crate::gui::help_tips::with_help_tip(resp, ui, label)
    };
    resp.clicked()
}
