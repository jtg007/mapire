//! Contextual Inspector Quick-Actions for Capture Flags (`emp_cap_point`, `emp_cap_model`, and
//! `flagpole` props): Start-Team, capture duration, resource reward, ticket penalty, and 1-click
//! `"Bei Einnahme"` I/O wiring to doors, spawns, relays, or HUD hints.

use std::collections::{BTreeMap, BTreeSet};

use egui::{RichText, Ui, vec2};
use omni_session::{Command, Entity, IoConnection, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::inspector_cards::draw_card_eyebrow;
use crate::gui::prop_companion_presets::make_capture_point_zone;
use crate::gui::prop_quick_actions::{
    format_clean_num, prop_ci, quick_chip, quick_chip_row, quick_number_chip_row,
};
use crate::gui::state::EditorUiState;
use crate::gui::theme;

/// Computes the next unused `pointNumber` across all `emp_cap_point` entities in `session`.
pub(crate) fn next_capture_point_number(session: &Session) -> u32 {
    let mut max_n = 0u32;
    for ent in &session.map().entities {
        if ent.classname.eq_ignore_ascii_case("emp_cap_point")
            && let Some(n) = prop_ci(ent, "pointNumber").and_then(|v| v.parse::<u32>().ok())
        {
            max_n = max_n.max(n);
        }
    }
    max_n + 1
}

/// Builds an atomic `Command::SetConnections` wiring a capture-flag action (`OnNFCap` / `OnImpCap`
/// / `OnNeutral`) onto `cap_point` for `team_mode` (`0` = Both, `1` = NF only, `2` = BE only) and
/// `action_kind` (`0` = Trigger, `1` = Open/Close door, `2` = Enable/Disable spawn, `3` = HUD text).
pub(crate) fn build_flag_capture_io_command(
    cap_point: &Entity,
    target_name: &str,
    team_mode: u8,
    action_kind: u8,
) -> Option<Command> {
    let target = target_name.trim();
    if target.is_empty() {
        return None;
    }
    let mut conns = cap_point.connections.clone();
    let mut push_unique = |output: &str, input: &str| {
        let dup = conns.iter().any(|c| {
            c.output.eq_ignore_ascii_case(output)
                && c.target.eq_ignore_ascii_case(target)
                && c.input.eq_ignore_ascii_case(input)
        });
        if !dup {
            conns.push(IoConnection {
                output: output.to_owned(),
                target: target.to_owned(),
                input: input.to_owned(),
                parameter: String::new(),
                delay: 0.0,
                refire_count: -1,
            });
        }
    };

    let input_on = match action_kind {
        1 => "Open",
        2 => "InputEnable",
        3 => "Display",
        _ => "Trigger",
    };
    let input_off = match action_kind {
        1 => Some("Close"),
        2 => Some("InputDisable"),
        _ => None,
    };

    match team_mode {
        1 => {
            push_unique("OnNFCap", input_on);
            if let Some(off) = input_off {
                push_unique("OnImpCap", off);
                push_unique("OnNeutral", off);
            }
        }
        2 => {
            push_unique("OnImpCap", input_on);
            if let Some(off) = input_off {
                push_unique("OnNFCap", off);
                push_unique("OnNeutral", off);
            }
        }
        _ => {
            push_unique("OnNFCap", input_on);
            push_unique("OnImpCap", input_on);
        }
    }

    Some(Command::SetConnections {
        target: cap_point.id.clone(),
        connections: conns,
    })
}

fn resolve_linked_cap_point<'a>(session: &'a Session, entity: &'a Entity) -> Option<&'a Entity> {
    if entity.classname.eq_ignore_ascii_case("emp_cap_point") {
        return Some(entity);
    }
    if let Some(pn) = prop_ci(entity, "pointNumber")
        && let Some(found) = session.map().entities.iter().find(|e| {
            e.classname.eq_ignore_ascii_case("emp_cap_point")
                && prop_ci(e, "pointNumber") == Some(pn)
        })
    {
        return Some(found);
    }
    let orig = entity.origin()?;
    session
        .map()
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_cap_point"))
        .filter_map(|e| Some((e, e.origin()?.distance_squared(orig))))
        .filter(|(_, d2)| *d2 <= 640.0 * 640.0)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(e, _)| e)
}

pub(crate) fn draw_flag_quick_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let cap_opt = resolve_linked_cap_point(session, entity);

    theme::studio_card_frame().show(ui, |ui| {
        let tag = cap_opt
            .and_then(|c| prop_ci(c, "pointNumber"))
            .map(|n| format!("P{n}"))
            .unwrap_or_else(|| if de { "FLAGGE" } else { "FLAG" }.to_owned());
        draw_card_eyebrow(
            ui,
            if de {
                "FLAGGE · BEI EINNAHME"
            } else {
                "FLAG · ON CAPTURE"
            },
            &tag,
        );
        ui.add_space(5.0);
        ui.spacing_mut().item_spacing.y = 5.0;

        let Some(cap) = cap_opt else {
            ui.label(
                RichText::new(if de {
                    "Noch keine Einnahme-Zone mit diesem Flaggenmast verbunden."
                } else {
                    "No capture zone linked to this flagpole yet."
                })
                .size(10.5)
                .color(theme::TEXT_MUTED),
            );
            if let Some(orig) = entity.origin() {
                let mk_lbl = if de {
                    "+ Spielbare Einnahme-Zone anlegen"
                } else {
                    "+ Create playable capture zone"
                };
                let mk_btn = ui.button(RichText::new(mk_lbl).size(11.0));
                if crate::gui::help_tips::with_help_tip(mk_btn, ui, mk_lbl).clicked() {
                    let next_n = next_capture_point_number(session);
                    let mut cmds = vec![make_capture_point_zone(orig, next_n)];
                    if entity.classname.eq_ignore_ascii_case("emp_cap_model") {
                        cmds.push(Command::Set {
                            target: entity.id.clone(),
                            properties: BTreeMap::from([(
                                "pointNumber".to_owned(),
                                next_n.to_string(),
                            )]),
                            remove: Vec::new(),
                        });
                    }
                    actions.push(UiAction::ApplyCommands(cmds));
                }
            }
            return;
        };

        if cap.id != entity.id {
            ui.horizontal(|ui| {
                let loc = prop_ci(cap, "locationName").unwrap_or(&cap.id);
                ui.label(
                    RichText::new(format!("Zone: {loc}"))
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                let sz_lbl = if de { "Zone wählen" } else { "Select zone" };
                let sz_btn = ui.small_button(sz_lbl);
                if crate::gui::help_tips::with_help_tip(sz_btn, ui, sz_lbl).clicked() {
                    actions.push(UiAction::SelectIds(vec![cap.id.clone()]));
                }
            });
        }

        let owner = prop_ci(cap, "teamOwner").unwrap_or("0");
        quick_chip_row(
            ui,
            if de { "Start:" } else { "Owner:" },
            &[("Neutral", "0"), ("NF", "1"), ("BE", "2")],
            owner,
            |val| {
                actions.push(UiAction::ApplyCommands(vec![Command::Set {
                    target: cap.id.clone(),
                    properties: BTreeMap::from([
                        ("teamOwner".to_owned(), val.to_owned()),
                        ("canNFCap".to_owned(), "1".to_owned()),
                        ("canImpCap".to_owned(), "1".to_owned()),
                        ("playersRequiredNF".to_owned(), "1".to_owned()),
                        ("playersRequiredImp".to_owned(), "1".to_owned()),
                    ]),
                    remove: Vec::new(),
                }]));
            },
        );

        let cap_time_val: f64 = prop_ci(cap, "timeToCap")
            .and_then(|v| v.parse().ok())
            .unwrap_or(10.0);
        if let Some(next) = quick_number_chip_row(
            ui,
            ("flag_time", &cap.id),
            if de { "Dauer:" } else { "Time:" },
            &[("5s", 5.0), ("10s", 10.0), ("15s", 15.0)],
            cap_time_val,
            1.0..=120.0,
            1.0,
            0,
            " s",
        ) {
            let val = format_clean_num(next);
            actions.push(UiAction::ApplyCommands(vec![Command::Set {
                target: cap.id.clone(),
                properties: BTreeMap::from([
                    ("timeToCap".to_owned(), val.clone()),
                    ("timeToNeutral".to_owned(), val),
                ]),
                remove: Vec::new(),
            }]));
        }

        let res_give_val: f64 = prop_ci(cap, "resToGiveNF")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        if let Some(next) = quick_number_chip_row(
            ui,
            ("flag_res", &cap.id),
            if de { "Ress./s:" } else { "Res/s:" },
            &[("0", 0.0), ("1", 1.0), ("2", 2.0), ("4", 4.0)],
            res_give_val,
            0.0..=50.0,
            0.5,
            1,
            "",
        ) {
            let val = format_clean_num(next);
            actions.push(UiAction::ApplyCommands(vec![Command::Set {
                target: cap.id.clone(),
                properties: BTreeMap::from([
                    ("resToGiveNF".to_owned(), val.clone()),
                    ("resToGiveImp".to_owned(), val),
                ]),
                remove: Vec::new(),
            }]));
        }

        let reinf_take_val: f64 = prop_ci(cap, "reinfToTakeNF")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        if let Some(next) = quick_number_chip_row(
            ui,
            ("flag_reinf", &cap.id),
            if de { "Tick./s:" } else { "Bleed/s:" },
            &[("0", 0.0), ("0.5", 0.5), ("1", 1.0), ("2", 2.0)],
            reinf_take_val,
            0.0..=20.0,
            0.25,
            2,
            "",
        ) {
            let val = format_clean_num(next);
            actions.push(UiAction::ApplyCommands(vec![Command::Set {
                target: cap.id.clone(),
                properties: BTreeMap::from([
                    ("reinfToTakeNF".to_owned(), val.clone()),
                    ("reinfToTakeImp".to_owned(), val),
                ]),
                remove: Vec::new(),
            }]));
        }

        ui.separator();
        let action_lbl = ui.label(
            RichText::new(if de {
                "Aktion bei Einnahme hinzufügen:"
            } else {
                "Add action on capture:"
            })
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
            for (idx, lbl) in [
                (0u8, if de { "Ereignis" } else { "Trigger" }),
                (1u8, if de { "Tor/Tür" } else { "Door" }),
                (2u8, "Spawn"),
                (3u8, if de { "Hinweis" } else { "HUD Text" }),
            ] {
                if quick_chip(ui, lbl, state.flag_action_kind == idx) {
                    state.flag_action_kind = idx;
                }
            }
        });

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            for (idx, lbl) in [
                (0u8, if de { "Beide" } else { "Both" }),
                (1u8, if de { "Nur NF" } else { "NF only" }),
                (2u8, if de { "Nur BE" } else { "BE only" }),
            ] {
                if quick_chip(ui, lbl, state.flag_action_team == idx) {
                    state.flag_action_team = idx;
                }
            }
        });

        let candidates = collect_flag_action_targets(session, state.flag_action_kind);
        if state.flag_action_target.is_empty()
            && let Some((first_name, _)) = candidates.first()
        {
            state.flag_action_target = first_name.clone();
        }
        let selected_label = if state.flag_action_target.is_empty() {
            if de {
                "Ziel wählen..."
            } else {
                "Pick target..."
            }
            .to_owned()
        } else {
            state.flag_action_target.clone()
        };
        ui.horizontal(|ui| {
            let cb_resp = egui::ComboBox::from_id_salt(("flag_action_target_cb", &cap.id))
                .width((ui.available_width() - 88.0).max(90.0))
                .selected_text(RichText::new(&selected_label).size(10.5))
                .show_ui(ui, |ui| {
                    if candidates.is_empty() {
                        ui.label(
                            RichText::new(if de {
                                "Keine benannten Ziele in der Map"
                            } else {
                                "No named targets in map"
                            })
                            .size(10.5)
                            .color(theme::TEXT_SUBTLE),
                        );
                    }
                    for (tname, cls) in &candidates {
                        let txt = format!("{tname}  ({cls})");
                        if ui
                            .selectable_label(state.flag_action_target == *tname, txt)
                            .clicked()
                        {
                            state.flag_action_target = tname.clone();
                        }
                    }
                });
            cb_resp.response.labelled_by(action_lbl.id);
            let can_wire = !state.flag_action_target.trim().is_empty();
            let link_lbl = if de { "+ Verknüpfen" } else { "+ Link" };
            let link_btn = ui.add_enabled(
                can_wire,
                egui::Button::new(RichText::new(link_lbl).size(10.5)),
            );
            if crate::gui::help_tips::with_help_tip(link_btn, ui, link_lbl).clicked()
                && let Some(cmd) = build_flag_capture_io_command(
                    cap,
                    &state.flag_action_target,
                    state.flag_action_team,
                    state.flag_action_kind,
                )
            {
                actions.push(UiAction::ApplyCommands(vec![cmd]));
            }
        });

        let nf_cnt = cap
            .connections
            .iter()
            .filter(|c| c.output.eq_ignore_ascii_case("OnNFCap"))
            .count();
        let be_cnt = cap
            .connections
            .iter()
            .filter(|c| c.output.eq_ignore_ascii_case("OnImpCap"))
            .count();
        if nf_cnt > 0 || be_cnt > 0 {
            ui.label(
                RichText::new(if de {
                    format!(
                        "Aktiv: {nf_cnt}x NF · {be_cnt}x BE (Details unten unter Ein-/Ausgänge)"
                    )
                } else {
                    format!("Active: {nf_cnt}x NF · {be_cnt}x BE (see I/O below)")
                })
                .size(9.5)
                .color(theme::TEXT_SUBTLE),
            );
        }
    });
}

fn collect_flag_action_targets(session: &Session, action_kind: u8) -> Vec<(String, String)> {
    let mut preferred = Vec::new();
    let mut others = Vec::new();
    let mut seen = BTreeSet::new();
    for ent in &session.map().entities {
        let Some(tn) = prop_ci(ent, "targetname") else {
            continue;
        };
        if !seen.insert(tn.to_ascii_lowercase()) {
            continue;
        }
        let cls = ent.classname.to_ascii_lowercase();
        let matches_kind = match action_kind {
            1 => cls.contains("door") || cls == "func_movelinear" || cls == "func_brush",
            2 => cls.starts_with("emp_info_player_") || cls.starts_with("emp_resource_point"),
            3 => cls == "game_text" || cls == "ambient_generic",
            _ => cls == "logic_relay" || cls == "logic_timer" || cls == "logic_case",
        };
        let entry = (tn.to_owned(), ent.classname.clone());
        if matches_kind {
            preferred.push(entry);
        } else {
            others.push(entry);
        }
    }
    preferred.sort_by(|a, b| a.0.cmp(&b.0));
    others.sort_by(|a, b| a.0.cmp(&b.0));
    preferred.extend(others.into_iter().take(24));
    preferred
}
