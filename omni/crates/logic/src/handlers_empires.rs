use crate::sim_scenario::EmpiresRuntime;
use crate::sim_util::{
    EPS, format_num, parse_f64, parse_i32, parse_research_event_param, parse_u32, research_kind_bit,
};
use crate::state::{ClassState, HandlerEffect, RuntimeEntity};

/// Handles inputs for `emp_logic_playercount_listener`.
pub(crate) fn apply_emp_player_listener(
    ent: &mut RuntimeEntity,
    inp: &str,
    param: &str,
    runtime: &mut EmpiresRuntime,
    fx: &mut Vec<HandlerEffect>,
) {
    let ClassState::EmpPlayerListener {
        team_num,
        alive_only,
        last_value,
    } = &mut ent.kind
    else {
        return;
    };

    match inp {
        "enable" => {
            ent.disabled = false;
            emit_out_value_if_changed(runtime.players(*team_num, *alive_only), last_value, fx);
        }
        "disable" => ent.disabled = true,
        "toggle" => {
            ent.disabled = !ent.disabled;
            if !ent.disabled {
                emit_out_value_if_changed(runtime.players(*team_num, *alive_only), last_value, fx);
            }
        }
        "getvalue" => {
            let v = runtime.players(*team_num, *alive_only);
            fx.push(HandlerEffect::FireOutput {
                output: "OnGetValue".into(),
                param: v.to_string(),
            });
        }
        "setplayers" => {
            let count = parse_u32(Some(param), 0);
            runtime.set_players(*team_num, count);
            if !ent.disabled {
                emit_out_value_if_changed(runtime.players(*team_num, *alive_only), last_value, fx);
            }
        }
        _ => {}
    }
}

/// Handles inputs for `emp_logic_research_listener`.
pub(crate) fn apply_emp_research_listener(
    ent: &mut RuntimeEntity,
    inp: &str,
    param: &str,
    fx: &mut Vec<HandlerEffect>,
) {
    match inp {
        "enable" => ent.disabled = false,
        "disable" => ent.disabled = true,
        "toggle" => ent.disabled = !ent.disabled,
        "fireresearch" => {
            let Some((team_num, event_kind, research_name)) = parse_research_event_param(param)
            else {
                fx.push(HandlerEffect::Warning(format!(
                    "Ignored malformed FireResearch `{param}` on `{}` (expected `team:kind:name`)",
                    ent.display_name()
                )));
                return;
            };
            fx.push(HandlerEffect::BroadcastResearch {
                team_num,
                event_kind,
                research_name,
            });
        }
        _ => {}
    }
}

/// Tests whether an `emp_logic_research_listener` matches a research event and updates its count.
pub(crate) fn match_research_listener(
    ent: &mut RuntimeEntity,
    event_team: i32,
    event_kind: &str,
    research_name: &str,
) -> Option<String> {
    if ent.killed || ent.disabled {
        return None;
    }
    let ClassState::EmpResearchListener {
        team_num,
        research_name: filter_name,
        listen_mask,
        events_matched,
    } = &mut ent.kind
    else {
        return None;
    };

    let team_ok = *team_num == 0 || event_team == 0 || *team_num == event_team;
    if !team_ok {
        return None;
    }
    let bit = research_kind_bit(event_kind)?;
    if (*listen_mask & bit) == 0 {
        return None;
    }
    let filter_trim = filter_name.trim();
    let name_ok = filter_trim.is_empty()
        || filter_trim.eq_ignore_ascii_case("all")
        || filter_trim.eq_ignore_ascii_case(research_name.trim());
    if !name_ok {
        return None;
    }

    *events_matched += 1;
    Some(format!(
        "{event_team}:{}:{research_name}",
        event_kind.trim().to_ascii_lowercase()
    ))
}

/// Handles inputs for `emp_logic_resource_listener`.
pub(crate) fn apply_emp_resource_listener(
    ent: &mut RuntimeEntity,
    inp: &str,
    param: &str,
    runtime: &mut EmpiresRuntime,
    fx: &mut Vec<HandlerEffect>,
) {
    let ClassState::EmpResourceListener {
        team_num,
        last_value,
    } = &mut ent.kind
    else {
        return;
    };

    match inp {
        "enable" => {
            ent.disabled = false;
            emit_out_value_if_changed(runtime.resources(*team_num).round() as i32, last_value, fx);
        }
        "disable" => ent.disabled = true,
        "toggle" => {
            ent.disabled = !ent.disabled;
            if !ent.disabled {
                emit_out_value_if_changed(
                    runtime.resources(*team_num).round() as i32,
                    last_value,
                    fx,
                );
            }
        }
        "getvalue" => {
            let v = runtime.resources(*team_num).round() as i32;
            fx.push(HandlerEffect::FireOutput {
                output: "OnGetValue".into(),
                param: v.to_string(),
            });
        }
        "setresources" => {
            let amt = parse_f64(Some(param), runtime.resources(*team_num));
            runtime.set_resources(*team_num, amt);
            if !ent.disabled {
                emit_out_value_if_changed(
                    runtime.resources(*team_num).round() as i32,
                    last_value,
                    fx,
                );
            }
        }
        _ => {}
    }
}

/// Handles inputs for `emp_logic_ticket_listener`.
pub(crate) fn apply_emp_ticket_listener(
    ent: &mut RuntimeEntity,
    inp: &str,
    param: &str,
    runtime: &mut EmpiresRuntime,
    fx: &mut Vec<HandlerEffect>,
) {
    let ClassState::EmpTicketListener {
        team_num,
        last_value,
    } = &mut ent.kind
    else {
        return;
    };

    match inp {
        "enable" => {
            ent.disabled = false;
            emit_out_value_if_changed(runtime.tickets(*team_num), last_value, fx);
        }
        "disable" => ent.disabled = true,
        "toggle" => {
            ent.disabled = !ent.disabled;
            if !ent.disabled {
                emit_out_value_if_changed(runtime.tickets(*team_num), last_value, fx);
            }
        }
        "getvalue" => {
            let v = runtime.tickets(*team_num);
            fx.push(HandlerEffect::FireOutput {
                output: "OnGetValue".into(),
                param: v.to_string(),
            });
        }
        "settickets" => {
            let tickets = parse_i32(Some(param), runtime.tickets(*team_num));
            runtime.set_tickets(*team_num, tickets);
            if !ent.disabled {
                emit_out_value_if_changed(runtime.tickets(*team_num), last_value, fx);
            }
        }
        _ => {}
    }
}

/// Handles inputs for `emp_logic_resource_drain`.
pub(crate) fn apply_emp_resource_drain(
    ent: &mut RuntimeEntity,
    inp: &str,
    fx: &mut Vec<HandlerEffect>,
) {
    let ClassState::EmpResourceDrain {
        total_collected,
        starved,
        limit_reached,
        ..
    } = &mut ent.kind
    else {
        return;
    };

    match inp {
        "enable" => ent.disabled = false,
        "disable" => {
            ent.disabled = true;
            *starved = false;
        }
        "toggle" => {
            ent.disabled = !ent.disabled;
            if ent.disabled {
                *starved = false;
            }
        }
        "getisstarved" => {
            fx.push(HandlerEffect::FireOutput {
                output: if *starved {
                    "OnGetValueStarved"
                } else {
                    "OnGetValueHealthy"
                }
                .into(),
                param: String::new(),
            });
        }
        "gettotalcollected" => {
            fx.push(HandlerEffect::FireOutput {
                output: "OnGetValueTotal".into(),
                param: format_num(*total_collected),
            });
        }
        "resettotalcollected" => {
            *total_collected = 0.0;
            *limit_reached = false;
        }
        _ => {}
    }
}

/// Output emitted by one 1.0s resource-drain tick.
pub(crate) struct DrainTickEvent {
    pub entity_idx: usize,
    pub output: &'static str,
    pub param: String,
}

/// Runs one deterministic 1.0s tick across all enabled `emp_logic_resource_drain` entities in
/// descending `DrainPriority` order (ties broken by entity index).
/// Returns `(drain_outputs, changed_teams)` where `changed_teams` lists teams whose resource pool
/// decreased.
pub(crate) fn process_drain_tick(
    entities: &mut [RuntimeEntity],
    runtime: &mut EmpiresRuntime,
) -> (Vec<DrainTickEvent>, Vec<i32>) {
    let mut active: Vec<(i32, usize)> = entities
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            if e.killed || e.disabled {
                return None;
            }
            if let ClassState::EmpResourceDrain { drain_priority, .. } = e.kind {
                Some((drain_priority, idx))
            } else {
                None
            }
        })
        .collect();
    active.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut events = Vec::new();
    let mut nf_changed = false;
    let mut be_changed = false;

    for (_, idx) in active {
        let ent = &mut entities[idx];
        let ClassState::EmpResourceDrain {
            team_num,
            drain_amount,
            resource_limit,
            total_collected,
            starved,
            limit_reached,
            ..
        } = &mut ent.kind
        else {
            continue;
        };

        if *drain_amount <= EPS {
            continue;
        }
        let effective_drain = if *resource_limit > 0 {
            let remaining = (*resource_limit as f64 - *total_collected).max(0.0);
            if remaining <= EPS {
                ent.disabled = true;
                *limit_reached = true;
                continue;
            }
            drain_amount.min(remaining)
        } else {
            *drain_amount
        };

        let was_starved = *starved;
        let team = *team_num;
        let pool_opt = runtime.resources_mut(team);
        if let Some(pool) = pool_opt
            && *pool + EPS >= effective_drain
        {
            *pool = (*pool - effective_drain).max(0.0);
            *total_collected += effective_drain;
            *starved = false;
            if team == 2 {
                nf_changed = true;
            } else if team == 3 {
                be_changed = true;
            }
            if was_starved {
                events.push(DrainTickEvent {
                    entity_idx: idx,
                    output: "OnEndStarve",
                    param: String::new(),
                });
            }
            if *resource_limit > 0 && *total_collected + EPS >= *resource_limit as f64 {
                ent.disabled = true;
                *limit_reached = true;
                events.push(DrainTickEvent {
                    entity_idx: idx,
                    output: "OnReachLimit",
                    param: format_num(*total_collected),
                });
            }
        } else {
            *starved = true;
            if !was_starved {
                events.push(DrainTickEvent {
                    entity_idx: idx,
                    output: "OnStartStarve",
                    param: String::new(),
                });
            }
        }
    }

    let mut changed_teams = Vec::new();
    if nf_changed {
        changed_teams.push(2);
    }
    if be_changed {
        changed_teams.push(3);
    }
    (events, changed_teams)
}

/// Evaluates an enabled value listener (`playercount`, `resource`, or `ticket`) and emits
/// `OutValue` when its integer value changes.
pub(crate) fn poll_listener_out_value(
    ent: &mut RuntimeEntity,
    runtime: &EmpiresRuntime,
    only_teams: Option<&[i32]>,
) -> Option<String> {
    if ent.killed || ent.disabled {
        return None;
    }
    let matches_team = |tn: i32| -> bool {
        match only_teams {
            None => true,
            Some(teams) => tn == 0 || teams.contains(&tn),
        }
    };
    match &mut ent.kind {
        ClassState::EmpPlayerListener {
            team_num,
            alive_only,
            last_value,
        } if only_teams.is_none() => {
            let v = runtime.players(*team_num, *alive_only);
            if *last_value != Some(v) {
                *last_value = Some(v);
                Some(v.to_string())
            } else {
                None
            }
        }
        ClassState::EmpResourceListener {
            team_num,
            last_value,
        } if matches_team(*team_num) => {
            let v = runtime.resources(*team_num).round() as i32;
            if *last_value != Some(v) {
                *last_value = Some(v);
                Some(v.to_string())
            } else {
                None
            }
        }
        ClassState::EmpTicketListener {
            team_num,
            last_value,
        } if only_teams.is_none() => {
            let v = runtime.tickets(*team_num);
            if *last_value != Some(v) {
                *last_value = Some(v);
                Some(v.to_string())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn emit_out_value_if_changed(
    value: i32,
    last_value: &mut Option<i32>,
    fx: &mut Vec<HandlerEffect>,
) {
    if *last_value != Some(value) {
        *last_value = Some(value);
        fx.push(HandlerEffect::FireOutput {
            output: "OutValue".into(),
            param: value.to_string(),
        });
    }
}
