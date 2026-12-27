//! Deterministic Secret-Weapon Source SDK 2013 & Empires I/O simulator handlers.
//!
//! Supports `water_lod_control`, `trigger_portal`, `trigger_vphysics_motion`,
//! `func_water_analog`, `momentary_rot_button`, `color_correction`,
//! `material_modify_control`, `logic_measure_movement`, and
//! `emp_eng_map_brush` / `emp_eng_map_model`.

use std::collections::BTreeMap;

use omni_map::Entity;
use serde_json::{Value, json};

use crate::model::entity_kv;
use crate::sim_util::{format_num, parse_bool, parse_f64, parse_i32};
use crate::state::{ClassState, HandlerEffect, RuntimeEntity};

/// Initializes `ClassState` for Secret-Weapon Source/Empires entity classes.
pub(crate) fn init_secret_weapon_state(
    cl: &str,
    ent: &Entity,
    sf: i32,
    start_disabled: bool,
) -> Option<(bool, ClassState)> {
    match cl {
        "water_lod_control" => Some((
            start_disabled,
            ClassState::WaterLodControl {
                start_dist: parse_f64(entity_kv(ent, "cheapwaterstartdistance"), 1000.0),
                end_dist: parse_f64(entity_kv(ent, "cheapwaterenddistance"), 2000.0),
            },
        )),
        "trigger_portal" => Some((
            start_disabled,
            ClassState::TriggerPortal {
                remote_portal: entity_kv(ent, "remoteportal")
                    .map(str::trim)
                    .unwrap_or("")
                    .to_owned(),
            },
        )),
        "trigger_vphysics_motion" => Some((
            start_disabled,
            ClassState::VPhysicsMotion {
                gravity_scale: parse_f64(
                    entity_kv(ent, "setgravityscale").or_else(|| entity_kv(ent, "gravityscale")),
                    1.0,
                ),
                additional_air_density: parse_f64(
                    entity_kv(ent, "setadditionalairdensity")
                        .or_else(|| entity_kv(ent, "additionalairdensity"))
                        .or_else(|| entity_kv(ent, "airdensity")),
                    0.0,
                ),
                velocity_limit: parse_f64(
                    entity_kv(ent, "setvelocitylimit").or_else(|| entity_kv(ent, "velocitylimit")),
                    0.0,
                ),
                velocity_limit_delta: parse_f64(
                    entity_kv(ent, "setvelocitylimitdelta")
                        .or_else(|| entity_kv(ent, "velocitylimitdelta")),
                    0.0,
                ),
                linear_force: parse_f64(
                    entity_kv(ent, "setlinearforce").or_else(|| entity_kv(ent, "linearforce")),
                    0.0,
                ),
            },
        )),
        "func_water_analog" => Some((
            false,
            ClassState::WaterAnalog {
                position: parse_f64(entity_kv(ent, "startposition"), 0.0).clamp(0.0, 1.0),
            },
        )),
        "momentary_rot_button" => Some((
            false,
            ClassState::MomentaryRotButton {
                locked: (sf & 2048) != 0 || parse_bool(entity_kv(ent, "startlocked"), false),
                position: parse_f64(entity_kv(ent, "startposition"), 0.0).clamp(0.0, 1.0),
            },
        )),
        "color_correction" => Some((start_disabled, ClassState::ColorCorrection)),
        "material_modify_control" => Some((
            false,
            ClassState::MaterialModifyControl {
                last_value: String::new(),
            },
        )),
        "logic_measure_movement" => Some((
            start_disabled,
            ClassState::MeasureMovement {
                target_scale: parse_f64(entity_kv(ent, "targetscale"), 1.0),
            },
        )),
        "emp_eng_map_brush" | "emp_eng_map_model" => {
            let initial_owner = parse_i32(entity_kv(ent, "initialowner"), 1);
            let disabled = initial_owner == 0 || start_disabled;
            Some((
                disabled,
                ClassState::EmpEngMapObject {
                    is_brush: cl == "emp_eng_map_brush",
                    owner_team: initial_owner,
                },
            ))
        }
        _ => None,
    }
}

/// Applies deterministic inputs for all Secret-Weapon `ClassState` variants.
pub(crate) fn apply_secret_weapon_input(
    ent: &mut RuntimeEntity,
    inp: &str,
    param: &str,
    fx: &mut Vec<HandlerEffect>,
) {
    let label = ent.display_name();
    match &mut ent.kind {
        ClassState::WaterLodControl {
            start_dist,
            end_dist,
        } => match inp {
            "setcheapwaterstartdistance" => {
                *start_dist = parse_f64(Some(param), *start_dist);
            }
            "setcheapwaterenddistance" => {
                *end_dist = parse_f64(Some(param), *end_dist);
            }
            _ => {}
        },
        ClassState::TriggerPortal { remote_portal } => match inp {
            "enable" => ent.disabled = false,
            "disable" => ent.disabled = true,
            "toggle" => ent.disabled = !ent.disabled,
            "setremoteportal" => *remote_portal = param.trim().to_owned(),
            _ => {}
        },
        ClassState::VPhysicsMotion {
            gravity_scale,
            additional_air_density,
            velocity_limit,
            velocity_limit_delta,
            linear_force,
        } => match inp {
            "enable" => ent.disabled = false,
            "disable" => ent.disabled = true,
            "toggle" => ent.disabled = !ent.disabled,
            "setgravityscale" => {
                *gravity_scale = parse_f64(Some(param), *gravity_scale);
            }
            "setadditionalairdensity" => {
                *additional_air_density = parse_f64(Some(param), *additional_air_density);
            }
            "setvelocitylimit" => {
                *velocity_limit = parse_f64(Some(param), *velocity_limit);
            }
            "setvelocitylimitdelta" => {
                *velocity_limit_delta = parse_f64(Some(param), *velocity_limit_delta);
            }
            "setlinearforce" => {
                *linear_force = parse_f64(Some(param), *linear_force);
            }
            "setlinearforceangles" => {
                fx.push(HandlerEffect::Warning(format!(
                    "`{label}` (`trigger_vphysics_motion`) received `SetLinearForceAngles` — commented out in halflife2.fgd; use signed `SetLinearForce` instead"
                )));
            }
            _ => {}
        },
        ClassState::WaterAnalog { position } => match inp {
            "open" => *position = 1.0,
            "close" => *position = 0.0,
            "setposition" => {
                *position = parse_f64(Some(param), *position).clamp(0.0, 1.0);
            }
            _ => {}
        },
        ClassState::MomentaryRotButton { locked, position } => match inp {
            "lock" => *locked = true,
            "unlock" => *locked = false,
            "setposition" | "setpositionimmediately" if !*locked => {
                *position = parse_f64(Some(param), *position).clamp(0.0, 1.0);
                fx.push(HandlerEffect::FireOutput {
                    output: "Position".into(),
                    param: format_num(*position),
                });
            }
            _ => {}
        },
        ClassState::ColorCorrection => match inp {
            "enable" => ent.disabled = false,
            "disable" => ent.disabled = true,
            _ => {}
        },
        ClassState::MaterialModifyControl { last_value } => match inp {
            "setmaterialvar" | "startfloatlerp" | "startanimsequence" => {
                *last_value = param.trim().to_owned();
            }
            "setmaterialvartocurrenttime" => {
                *last_value = "current_time".to_owned();
            }
            _ => {}
        },
        ClassState::MeasureMovement { target_scale } => match inp {
            "enable" => ent.disabled = false,
            "disable" => ent.disabled = true,
            "settargetscale" => {
                *target_scale = parse_f64(Some(param), *target_scale);
            }
            _ => {}
        },
        ClassState::EmpEngMapObject {
            is_brush,
            owner_team,
        } => match inp {
            "inputdisable" => {
                ent.disabled = true;
                *owner_team = 0;
            }
            "inputneutralenable" => {
                ent.disabled = false;
                *owner_team = 1;
            }
            "inputnfenable" | "inputnfownership" => {
                ent.disabled = false;
                *owner_team = 2;
            }
            "inputimpenable" | "inputimpownership" => {
                ent.disabled = false;
                *owner_team = 3;
            }
            "destroy" if *is_brush => {
                fx.push(HandlerEffect::Warning(format!(
                    "`{label}` (`emp_eng_map_brush`) received nonexistent `Destroy` input — use `InputDisable` per empires.fgd"
                )));
            }
            _ => {}
        },
        _ => {}
    }
}

/// Serializes Secret-Weapon `ClassState` fields into the entity snapshot map.
pub(crate) fn snapshot_secret_weapon(ent: &RuntimeEntity, state: &mut BTreeMap<String, Value>) {
    match &ent.kind {
        ClassState::WaterLodControl {
            start_dist,
            end_dist,
        } => {
            state.insert("start_dist".into(), json!(start_dist));
            state.insert("end_dist".into(), json!(end_dist));
        }
        ClassState::TriggerPortal { remote_portal } => {
            state.insert("remote_portal".into(), json!(remote_portal));
        }
        ClassState::VPhysicsMotion {
            gravity_scale,
            additional_air_density,
            velocity_limit,
            velocity_limit_delta,
            linear_force,
        } => {
            state.insert("gravity_scale".into(), json!(gravity_scale));
            state.insert(
                "additional_air_density".into(),
                json!(additional_air_density),
            );
            state.insert("velocity_limit".into(), json!(velocity_limit));
            state.insert("velocity_limit_delta".into(), json!(velocity_limit_delta));
            state.insert("linear_force".into(), json!(linear_force));
        }
        ClassState::WaterAnalog { position } => {
            state.insert("position".into(), json!(position));
        }
        ClassState::MomentaryRotButton { locked, position } => {
            state.insert("locked".into(), json!(locked));
            state.insert("position".into(), json!(position));
        }
        ClassState::ColorCorrection => {
            state.insert("enabled".into(), json!(!ent.disabled));
        }
        ClassState::MaterialModifyControl { last_value } => {
            state.insert("last_value".into(), json!(last_value));
        }
        ClassState::MeasureMovement { target_scale } => {
            state.insert("target_scale".into(), json!(target_scale));
        }
        ClassState::EmpEngMapObject { owner_team, .. } => {
            state.insert("owner_team".into(), json!(owner_team));
            state.insert("enabled".into(), json!(!ent.disabled));
        }
        _ => {}
    }
}
