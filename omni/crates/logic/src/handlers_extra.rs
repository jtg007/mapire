use crate::sim_util::{EPS, format_num, lcg_next, parse_bool, parse_f64, parse_i32, secs_to_us};
use crate::state::{ClassState, HandlerEffect, RuntimeConn, RuntimeEntity};

/// Handles universal Source `AddOutput`:
/// - `<output> <target>:<input>:<param>:<delay>:<refire>` (or `,` / `\x1b` delimited) appends a
///   dynamic runtime connection onto `ent.outputs`.
/// - Otherwise `<key> <value>` updates `ent.overrides` and live runtime fields on `ent`.
pub(crate) fn apply_add_output(ent: &mut RuntimeEntity, param: &str) -> Vec<HandlerEffect> {
    let trimmed = param.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let Some((head, rest)) = trimmed.split_once(char::is_whitespace) else {
        return vec![HandlerEffect::Warning(format!(
            "Ignored malformed AddOutput `{trimmed}` on `{}`",
            ent.display_name()
        ))];
    };
    let rest = rest.trim();
    if let Some(conn) = parse_dynamic_conn(head, rest) {
        ent.outputs.push(conn);
        return Vec::new();
    }
    apply_property_override(ent, head, rest);
    Vec::new()
}

fn parse_dynamic_conn(output_raw: &str, rest: &str) -> Option<RuntimeConn> {
    let output = output_raw.trim();
    if output.is_empty() || rest.is_empty() {
        return None;
    }
    let delim = if rest.contains('\x1b') {
        '\x1b'
    } else if rest.contains(':') {
        ':'
    } else if rest.contains(',') {
        ','
    } else {
        return None;
    };
    let parts: Vec<&str> = rest.split(delim).collect();
    if parts.len() < 2 {
        return None;
    }
    let output_l = output.to_ascii_lowercase();
    let looks_like_io =
        delim == '\x1b' || delim == ':' || output_l.starts_with("on") || parts.len() >= 4;
    if !looks_like_io {
        return None;
    }
    let target = parts[0].trim();
    let input = parts[1].trim();
    if target.is_empty() || input.is_empty() {
        return None;
    }
    let parameter = parts.get(2).copied().unwrap_or("").trim().to_owned();
    let delay_s = parse_f64(parts.get(3).copied(), 0.0).max(0.0);
    let raw_refire = parse_i32(parts.get(4).copied(), -1);
    let remaining = if raw_refire == 0 { -1 } else { raw_refire };
    Some(RuntimeConn {
        output: output.to_owned(),
        output_l,
        target: target.to_owned(),
        input: input.to_owned(),
        parameter,
        delay_us: secs_to_us(delay_s),
        remaining,
    })
}

fn apply_property_override(ent: &mut RuntimeEntity, key_raw: &str, val_raw: &str) {
    let key_l = key_raw.trim().to_ascii_lowercase();
    let val = val_raw.trim();
    if key_l.is_empty() {
        return;
    }
    ent.overrides.insert(key_l.clone(), val.to_owned());

    if key_l == "targetname" {
        ent.targetname = val.to_owned();
        ent.targetname_l = val.to_ascii_lowercase();
        return;
    }
    if key_l == "startdisabled" {
        ent.disabled = parse_bool(Some(val), ent.disabled);
        return;
    }
    if let Some(nn_str) = key_l.strip_prefix("case")
        && let Ok(nn) = nn_str.parse::<usize>()
        && (1..=16).contains(&nn)
        && let ClassState::Case {
            cases, shuffle_bag, ..
        } = &mut ent.kind
    {
        cases[nn - 1] = (!val.is_empty()).then(|| val.to_owned());
        shuffle_bag.clear();
        return;
    }

    match &mut ent.kind {
        ClassState::Button { locked, wait_s, .. } => match key_l.as_str() {
            "spawnflags" => *locked = (parse_i32(Some(val), 0) & 2048) != 0,
            "wait" => *wait_s = parse_f64(Some(val), *wait_s),
            _ => {}
        },
        ClassState::Door {
            open,
            locked,
            wait_s,
            ..
        } => match key_l.as_str() {
            "spawnflags" => {
                let sf = parse_i32(Some(val), 0);
                *open = (sf & 1) != 0;
                *locked = (sf & 2048) != 0;
            }
            "wait" => *wait_s = parse_f64(Some(val), *wait_s),
            _ => {}
        },
        ClassState::Relay { only_once, .. } if key_l == "spawnflags" => {
            *only_once = (parse_i32(Some(val), 0) & 1) != 0;
        }
        ClassState::Auto { remove_on_fire, .. } if key_l == "spawnflags" => {
            *remove_on_fire = (parse_i32(Some(val), 0) & 1) != 0;
        }
        ClassState::Timer { refire_us, .. } if key_l == "refiretime" => {
            *refire_us = secs_to_us(parse_f64(Some(val), 1.0).max(0.05));
        }
        ClassState::Branch { value } if key_l == "initialvalue" => {
            *value = parse_bool(Some(val), *value);
        }
        ClassState::MathCounter {
            value, min, max, ..
        } => match key_l.as_str() {
            "startvalue" => *value = parse_f64(Some(val), *value),
            "min" => *min = parse_f64(Some(val), *min),
            "max" => *max = parse_f64(Some(val), *max),
            _ => {}
        },
        ClassState::Compare {
            value,
            compare_value,
            ..
        } => match key_l.as_str() {
            "initialvalue" => *value = parse_f64(Some(val), *value),
            "comparevalue" => *compare_value = parse_f64(Some(val), *compare_value),
            _ => {}
        },
        ClassState::Light { on, pattern } => match key_l.as_str() {
            "spawnflags" => *on = (parse_i32(Some(val), 0) & 1) == 0,
            "pattern" => *pattern = val.to_owned(),
            _ => {}
        },
        ClassState::CapPoint {
            owner_team,
            nf_enabled,
            imp_enabled,
            ..
        } => match key_l.as_str() {
            "teamowner" | "startingowner" => *owner_team = parse_i32(Some(val), *owner_team),
            "cannfcap" => *nf_enabled = parse_bool(Some(val), *nf_enabled),
            "canimpcap" => *imp_enabled = parse_bool(Some(val), *imp_enabled),
            _ => {}
        },
        ClassState::EmpPlayerListener {
            team_num,
            alive_only,
            last_value,
        } => match key_l.as_str() {
            "teamnum" => {
                *team_num = crate::sim_util::parse_empires_team_num(Some(val), *team_num);
                *last_value = None;
            }
            "aliveonly" => {
                *alive_only = parse_bool(Some(val), *alive_only);
                *last_value = None;
            }
            _ => {}
        },
        ClassState::EmpResearchListener {
            team_num,
            research_name,
            listen_mask,
            ..
        } => match key_l.as_str() {
            "teamnum" => *team_num = crate::sim_util::parse_empires_team_num(Some(val), *team_num),
            "researchname" => *research_name = val.to_owned(),
            _ => {
                let bit = match key_l.as_str() {
                    "listenforcompleted" => Some(1 << 0),
                    "listenforcancelled" => Some(1 << 1),
                    "listenforbegun" => Some(1 << 2),
                    "listenforpaused" => Some(1 << 3),
                    "listenforresumed" => Some(1 << 4),
                    "listenforstarved" => Some(1 << 5),
                    "listenforreverted" => Some(1 << 6),
                    _ => None,
                };
                if let Some(b) = bit {
                    if parse_bool(Some(val), false) {
                        *listen_mask |= b;
                    } else {
                        *listen_mask &= !b;
                    }
                }
            }
        },
        ClassState::EmpResourceListener {
            team_num,
            last_value,
        }
        | ClassState::EmpTicketListener {
            team_num,
            last_value,
        } if key_l == "teamnum" => {
            *team_num = crate::sim_util::parse_empires_team_num(Some(val), *team_num);
            *last_value = None;
        }
        ClassState::EmpResourceDrain {
            team_num,
            drain_amount,
            drain_priority,
            resource_limit,
            ..
        } => match key_l.as_str() {
            "teamnum" => *team_num = crate::sim_util::parse_empires_team_num(Some(val), *team_num),
            "drainamount" => *drain_amount = parse_f64(Some(val), *drain_amount).max(0.0),
            "drainpriority" => *drain_priority = parse_i32(Some(val), *drain_priority),
            "resourcelimit" => *resource_limit = parse_i32(Some(val), *resource_limit),
            _ => {}
        },
        _ => {}
    }
}

pub(crate) fn apply_logic_case(
    ent: &mut RuntimeEntity,
    inp: &str,
    param: &str,
    event_count: u64,
    fx: &mut Vec<HandlerEffect>,
) {
    let entity_idx = ent.entity_idx;
    let outputs = &ent.outputs;
    let ClassState::Case {
        cases,
        shuffle_bag,
        pick_count,
        last_case,
    } = &mut ent.kind
    else {
        return;
    };

    match inp {
        "invalue" => {
            let needle = param.trim();
            let matched = cases.iter().enumerate().find(|(_, slot)| {
                slot.as_deref()
                    .is_some_and(|s| s.trim().eq_ignore_ascii_case(needle))
            });
            if let Some((idx, _)) = matched {
                let out = format!("OnCase{:02}", idx + 1);
                *last_case = Some(out.clone());
                *pick_count += 1;
                fx.push(HandlerEffect::FireOutput {
                    output: out,
                    param: param.to_owned(),
                });
            } else {
                *last_case = Some("OnDefault".into());
                fx.push(HandlerEffect::FireOutput {
                    output: "OnDefault".into(),
                    param: param.to_owned(),
                });
            }
        }
        "pickrandom" => {
            let valid = valid_case_indices(cases, outputs);
            if valid.is_empty() {
                return;
            }
            let seed = mix_case_seed(entity_idx, event_count, *pick_count);
            let chosen = valid[((lcg_next(seed) >> 16) as usize) % valid.len()];
            let out = format!("OnCase{:02}", chosen + 1);
            *last_case = Some(out.clone());
            *pick_count += 1;
            fx.push(HandlerEffect::FireOutput {
                output: out,
                param: cases[chosen].clone().unwrap_or_default(),
            });
        }
        "pickrandomshuffle" => {
            let valid = valid_case_indices(cases, outputs);
            if valid.is_empty() {
                return;
            }
            shuffle_bag.retain(|idx| valid.contains(idx));
            if shuffle_bag.is_empty() {
                shuffle_bag.extend_from_slice(&valid);
                let mut rng = mix_case_seed(entity_idx, event_count, *pick_count);
                for i in (1..shuffle_bag.len()).rev() {
                    rng = lcg_next(rng);
                    let j = ((rng >> 16) as usize) % (i + 1);
                    shuffle_bag.swap(i, j);
                }
            }
            if let Some(chosen) = shuffle_bag.pop() {
                let out = format!("OnCase{:02}", chosen + 1);
                *last_case = Some(out.clone());
                *pick_count += 1;
                fx.push(HandlerEffect::FireOutput {
                    output: out,
                    param: cases[chosen].clone().unwrap_or_default(),
                });
            }
        }
        _ => {}
    }
}

fn valid_case_indices(
    cases: &[Option<String>; 16],
    outputs: &[crate::state::RuntimeConn],
) -> Vec<usize> {
    let mut valid = Vec::new();
    for (i, slot) in cases.iter().enumerate() {
        let out_l = format!("oncase{:02}", i + 1);
        let has_kv = slot.as_deref().is_some_and(|s| !s.trim().is_empty());
        let has_conn = outputs.iter().any(|c| c.output_l == out_l);
        if has_kv || has_conn {
            valid.push(i);
        }
    }
    valid
}

fn mix_case_seed(entity_idx: usize, event_count: u64, pick_count: u64) -> u64 {
    ((entity_idx as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ (event_count
            .wrapping_add(pick_count)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9))
}

pub(crate) fn apply_logic_compare(
    ent: &mut RuntimeEntity,
    inp: &str,
    param: &str,
    fx: &mut Vec<HandlerEffect>,
) {
    let ClassState::Compare {
        value,
        compare_value,
        last_result,
    } = &mut ent.kind
    else {
        return;
    };

    match inp {
        "setvalue" => *value = parse_f64(Some(param), *value),
        "setcomparevalue" => *compare_value = parse_f64(Some(param), *compare_value),
        "setvaluecompare" => {
            *value = parse_f64(Some(param), *value);
            emit_compare_outputs(*value, *compare_value, last_result, fx);
        }
        "compare" => emit_compare_outputs(*value, *compare_value, last_result, fx),
        _ => {}
    }
}

fn emit_compare_outputs(
    value: f64,
    compare_value: f64,
    last_result: &mut Option<String>,
    fx: &mut Vec<HandlerEffect>,
) {
    let val_s = format_num(value);
    if (value - compare_value).abs() <= EPS {
        *last_result = Some("equal".into());
        fx.push(HandlerEffect::FireOutput {
            output: "OnEqualTo".into(),
            param: val_s,
        });
    } else if value < compare_value {
        *last_result = Some("less".into());
        fx.push(HandlerEffect::FireOutput {
            output: "OnLessThan".into(),
            param: val_s.clone(),
        });
        fx.push(HandlerEffect::FireOutput {
            output: "OnNotEqualTo".into(),
            param: val_s,
        });
    } else {
        *last_result = Some("greater".into());
        fx.push(HandlerEffect::FireOutput {
            output: "OnGreaterThan".into(),
            param: val_s.clone(),
        });
        fx.push(HandlerEffect::FireOutput {
            output: "OnNotEqualTo".into(),
            param: val_s,
        });
    }
}
