use crate::handlers_empires::{
    apply_emp_player_listener, apply_emp_research_listener, apply_emp_resource_drain,
    apply_emp_resource_listener, apply_emp_ticket_listener,
};
use crate::handlers_extra::{apply_add_output, apply_logic_case, apply_logic_compare};
use crate::handlers_secret_weapons::apply_secret_weapon_input;
use crate::sim_scenario::EmpiresRuntime;
use crate::sim_util::{
    EPS, format_num, parse_bool, parse_empires_cap_owner, parse_f64, secs_to_us,
};
use crate::state::{ClassState, HandlerEffect, RuntimeEntity};

/// Applies one Source Engine input to `ent` and returns any outgoing events / timers to enqueue.
pub(crate) fn apply_input(
    ent: &mut RuntimeEntity,
    input_raw: &str,
    param: &str,
    event_count: u64,
    runtime: &mut EmpiresRuntime,
) -> Vec<HandlerEffect> {
    if ent.killed {
        return Vec::new();
    }
    let inp = input_raw.trim().to_ascii_lowercase();
    ent.received_inputs += 1;

    if inp == "kill" || inp == "killhierarchy" {
        ent.killed = true;
        ent.disabled = true;
        return Vec::new();
    }
    if inp == "addoutput" {
        return apply_add_output(ent, param);
    }
    if let Some(digit) = inp.strip_prefix("fireuser")
        && matches!(digit, "1" | "2" | "3" | "4")
    {
        return vec![HandlerEffect::FireOutput {
            output: format!("OnUser{digit}"),
            param: param.to_owned(),
        }];
    }

    let mut fx = Vec::new();
    let label = ent.display_name();

    match &mut ent.kind {
        ClassState::Button {
            locked,
            wait_s,
            pressed_count,
        } => match inp.as_str() {
            "lock" => *locked = true,
            "unlock" => *locked = false,
            "press" | "use" => {
                if *locked {
                    fx.push(HandlerEffect::FireOutput {
                        output: "OnUseLocked".into(),
                        param: String::new(),
                    });
                } else {
                    *pressed_count += 1;
                    fx.push(HandlerEffect::FireOutput {
                        output: "OnPressed".into(),
                        param: String::new(),
                    });
                    if *wait_s >= 0.0 {
                        fx.push(HandlerEffect::ScheduleSelfInput {
                            delay_us: secs_to_us(*wait_s),
                            input: "_ButtonOut".into(),
                        });
                    }
                }
            }
            "_buttonout" => {
                fx.push(HandlerEffect::FireOutput {
                    output: "OnOut".into(),
                    param: String::new(),
                });
            }
            _ => {}
        },
        ClassState::Door {
            open,
            locked,
            wait_s,
            open_count,
        } => match inp.as_str() {
            "lock" => *locked = true,
            "unlock" => *locked = false,
            "open" => open_door(open, *locked, *wait_s, open_count, &label, &mut fx),
            "close" => close_door(open, &mut fx),
            "toggle" => {
                if *open {
                    close_door(open, &mut fx);
                } else {
                    open_door(open, *locked, *wait_s, open_count, &label, &mut fx);
                }
            }
            _ => {}
        },
        ClassState::Relay {
            only_once,
            fired_once,
            trigger_count,
        } => match inp.as_str() {
            "enable" => ent.disabled = false,
            "disable" => ent.disabled = true,
            "toggle" => ent.disabled = !ent.disabled,
            "cancelpending" => {
                ent.cancel_gen += 1;
                fx.push(HandlerEffect::CancelPending);
            }
            "trigger" if !ent.disabled && !(*only_once && *fired_once) => {
                *fired_once = true;
                *trigger_count += 1;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnTrigger".into(),
                    param: param.to_owned(),
                });
                if *only_once {
                    ent.killed = true;
                }
            }
            _ => {}
        },
        ClassState::Timer {
            refire_us,
            tick_count,
        } => match inp.as_str() {
            "enable" => {
                let was_disabled = ent.disabled;
                ent.disabled = false;
                if was_disabled {
                    ent.cancel_gen += 1;
                    fx.push(HandlerEffect::ScheduleTimerTick {
                        delay_us: *refire_us,
                    });
                }
            }
            "disable" => {
                ent.disabled = true;
                ent.cancel_gen += 1;
            }
            "toggle" => {
                ent.disabled = !ent.disabled;
                ent.cancel_gen += 1;
                if !ent.disabled {
                    fx.push(HandlerEffect::ScheduleTimerTick {
                        delay_us: *refire_us,
                    });
                }
            }
            "refiretime" => {
                let secs = parse_f64(Some(param), (*refire_us as f64) / 1_000_000.0).max(0.05);
                *refire_us = secs_to_us(secs);
            }
            "firetimer" if !ent.disabled => {
                *tick_count += 1;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnTimer".into(),
                    param: String::new(),
                });
            }
            _ => {}
        },
        ClassState::Branch { value } => match inp.as_str() {
            "setvalue" => *value = parse_bool(Some(param), *value),
            "setvaluetest" => {
                *value = parse_bool(Some(param), *value);
                fx.push(HandlerEffect::FireOutput {
                    output: if *value { "OnTrue" } else { "OnFalse" }.into(),
                    param: String::new(),
                });
            }
            "toggle" => *value = !*value,
            "toggletest" => {
                *value = !*value;
                fx.push(HandlerEffect::FireOutput {
                    output: if *value { "OnTrue" } else { "OnFalse" }.into(),
                    param: String::new(),
                });
            }
            "test" => {
                fx.push(HandlerEffect::FireOutput {
                    output: if *value { "OnTrue" } else { "OnFalse" }.into(),
                    param: String::new(),
                });
            }
            _ => {}
        },
        ClassState::MathCounter {
            value,
            min,
            max,
            hit_min,
            hit_max,
        } => apply_math_counter(
            &mut ent.disabled,
            value,
            min,
            max,
            hit_min,
            hit_max,
            &inp,
            param,
            &mut fx,
        ),
        ClassState::Case { .. } => apply_logic_case(ent, &inp, param, event_count, &mut fx),
        ClassState::Compare { .. } => apply_logic_compare(ent, &inp, param, &mut fx),
        ClassState::Trigger {
            once,
            trigger_count,
        } => match inp.as_str() {
            "enable" => ent.disabled = false,
            "disable" => ent.disabled = true,
            "toggle" => ent.disabled = !ent.disabled,
            "starttouch" | "touchtest" if !ent.disabled => {
                *trigger_count += 1;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnStartTouch".into(),
                    param: String::new(),
                });
                fx.push(HandlerEffect::FireOutput {
                    output: "OnTrigger".into(),
                    param: String::new(),
                });
                if *once {
                    ent.disabled = true;
                    ent.killed = true;
                }
            }
            "endtouch" if !ent.disabled => {
                fx.push(HandlerEffect::FireOutput {
                    output: "OnEndTouch".into(),
                    param: String::new(),
                });
            }
            _ => {}
        },
        ClassState::Light { on, pattern } => match inp.as_str() {
            "turnon" => *on = true,
            "turnoff" => *on = false,
            "toggle" => *on = !*on,
            "setpattern" => *pattern = param.to_owned(),
            _ => {}
        },
        ClassState::CapPoint {
            owner_team,
            nf_enabled,
            imp_enabled,
            capture_count,
        } => match inp.as_str() {
            "enable" => ent.disabled = false,
            "disable" => ent.disabled = true,
            "inputnfenabled" | "inputnfenable" => *nf_enabled = true,
            "inputnfdisable" => *nf_enabled = false,
            "inputimpenable" | "inputbeenable" => *imp_enabled = true,
            "inputimpdisable" | "inputbedisable" => *imp_enabled = false,
            "capture" | "capnf" | "capimp" | "neutralize" | "setteam" | "capteam1" | "capteam2"
                if !ent.disabled =>
            {
                // Per `empires.fgd`: `emp_cap_point.teamOwner` uses 0=Neutral, 1=NF, 2=BE(Imp).
                let team = match inp.as_str() {
                    "neutralize" => 0,
                    "capnf" | "capteam1" => 1,
                    "capimp" | "capteam2" => 2,
                    _ => parse_empires_cap_owner(param),
                };
                let allowed = match team {
                    1 => *nf_enabled,
                    2 => *imp_enabled,
                    _ => true,
                };
                if allowed {
                    *owner_team = team;
                    *capture_count += 1;
                    let out = match team {
                        1 => "OnNFCap",
                        2 => "OnImpCap",
                        _ => "OnNeutral",
                    };
                    fx.push(HandlerEffect::FireOutput {
                        output: out.into(),
                        param: String::new(),
                    });
                }
            }
            _ => {}
        },
        ClassState::ResourcePoint { built_count } => match inp.as_str() {
            "inputenable" | "enable" => {
                ent.disabled = false;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnEnable".into(),
                    param: String::new(),
                });
            }
            "inputdisable" | "disable" => {
                ent.disabled = true;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnDisable".into(),
                    param: String::new(),
                });
            }
            "builtnf" if !ent.disabled => {
                *built_count += 1;
                ent.disabled = true;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnNFBuilt".into(),
                    param: String::new(),
                });
                fx.push(HandlerEffect::FireOutput {
                    output: "OnDisable".into(),
                    param: String::new(),
                });
            }
            "builtimp" | "builtbe" if !ent.disabled => {
                *built_count += 1;
                ent.disabled = true;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnImpBuilt".into(),
                    param: String::new(),
                });
                fx.push(HandlerEffect::FireOutput {
                    output: "OnDisable".into(),
                    param: String::new(),
                });
            }
            _ => {}
        },
        ClassState::EmpPlayerListener { .. } => {
            apply_emp_player_listener(ent, &inp, param, runtime, &mut fx);
        }
        ClassState::EmpResearchListener { .. } => {
            apply_emp_research_listener(ent, &inp, param, &mut fx);
        }
        ClassState::EmpResourceListener { .. } => {
            apply_emp_resource_listener(ent, &inp, param, runtime, &mut fx);
        }
        ClassState::EmpTicketListener { .. } => {
            apply_emp_ticket_listener(ent, &inp, param, runtime, &mut fx);
        }
        ClassState::EmpResourceDrain { .. } => {
            apply_emp_resource_drain(ent, &inp, &mut fx);
        }
        ClassState::Auto {
            remove_on_fire,
            fired,
        } => {
            if inp == "onmapspawn" || inp == "trigger" {
                *fired = true;
                fx.push(HandlerEffect::FireOutput {
                    output: "OnMapSpawn".into(),
                    param: String::new(),
                });
                if *remove_on_fire {
                    ent.killed = true;
                }
            }
        }
        ClassState::WaterLodControl { .. }
        | ClassState::TriggerPortal { .. }
        | ClassState::VPhysicsMotion { .. }
        | ClassState::WaterAnalog { .. }
        | ClassState::MomentaryRotButton { .. }
        | ClassState::ColorCorrection
        | ClassState::MaterialModifyControl { .. }
        | ClassState::MeasureMovement { .. }
        | ClassState::EmpEngMapObject { .. } => {
            apply_secret_weapon_input(ent, &inp, param, &mut fx);
        }
        ClassState::Generic => match inp.as_str() {
            "enable" | "inputenable" => ent.disabled = false,
            "disable" | "inputdisable" => ent.disabled = true,
            "toggle" => ent.disabled = !ent.disabled,
            _ => {}
        },
    }

    fx
}

fn open_door(
    open: &mut bool,
    locked: bool,
    wait_s: f64,
    open_count: &mut u64,
    label: &str,
    fx: &mut Vec<HandlerEffect>,
) {
    if locked {
        fx.push(HandlerEffect::Warning(format!(
            "Locked door `{label}` ignored `Open` (clear spawnflags 2048 or send `Unlock` first)"
        )));
        fx.push(HandlerEffect::FireOutput {
            output: "OnLockedUse".into(),
            param: String::new(),
        });
    } else if !*open {
        *open = true;
        *open_count += 1;
        fx.push(HandlerEffect::FireOutput {
            output: "OnOpen".into(),
            param: String::new(),
        });
        fx.push(HandlerEffect::FireOutput {
            output: "OnFullyOpen".into(),
            param: String::new(),
        });
        if wait_s >= 0.0 {
            fx.push(HandlerEffect::ScheduleSelfInput {
                delay_us: secs_to_us(wait_s),
                input: "Close".into(),
            });
        }
    }
}

fn close_door(open: &mut bool, fx: &mut Vec<HandlerEffect>) {
    if *open {
        *open = false;
        fx.push(HandlerEffect::FireOutput {
            output: "OnClose".into(),
            param: String::new(),
        });
        fx.push(HandlerEffect::FireOutput {
            output: "OnFullyClosed".into(),
            param: String::new(),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_math_counter(
    disabled: &mut bool,
    value: &mut f64,
    min: &mut f64,
    max: &mut f64,
    hit_min: &mut bool,
    hit_max: &mut bool,
    inp: &str,
    param: &str,
    fx: &mut Vec<HandlerEffect>,
) {
    match inp {
        "enable" => *disabled = false,
        "disable" => *disabled = true,
        "sethitmin" => *min = parse_f64(Some(param), *min),
        "sethitmax" => *max = parse_f64(Some(param), *max),
        "getvalue" => {
            fx.push(HandlerEffect::FireOutput {
                output: "OnGetValue".into(),
                param: format_num(*value),
            });
        }
        "add" | "subtract" | "multiply" | "divide" | "setvalue" | "setvaluenofire"
            if !*disabled =>
        {
            let dv = parse_f64(Some(param), 0.0);
            let mut next = match inp {
                "add" => *value + dv,
                "subtract" => *value - dv,
                "multiply" => *value * dv,
                "divide" => {
                    if dv.abs() > EPS {
                        *value / dv
                    } else {
                        *value
                    }
                }
                _ => dv,
            };
            let clamped = (*min != 0.0 || *max != 0.0) && *min < *max;
            if clamped {
                next = next.clamp(*min, *max);
            }
            *value = next;
            let num_s = format_num(next);
            if inp != "setvaluenofire" {
                fx.push(HandlerEffect::FireOutput {
                    output: "OutValue".into(),
                    param: num_s.clone(),
                });
            }
            if clamped {
                if next <= *min + EPS && !*hit_min {
                    *hit_min = true;
                    fx.push(HandlerEffect::FireOutput {
                        output: "OnHitMin".into(),
                        param: num_s.clone(),
                    });
                } else if next > *min + EPS {
                    *hit_min = false;
                }
                if next >= *max - EPS && !*hit_max {
                    *hit_max = true;
                    fx.push(HandlerEffect::FireOutput {
                        output: "OnHitMax".into(),
                        param: num_s,
                    });
                } else if next < *max - EPS {
                    *hit_max = false;
                }
            }
        }
        _ => {}
    }
}
