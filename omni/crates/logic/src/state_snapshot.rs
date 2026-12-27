use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::handlers_secret_weapons::snapshot_secret_weapon;
use crate::model::EntitySimState;
use crate::state::{ClassState, RuntimeEntity};

/// Produces a deterministic JSON snapshot of one simulated entity's final runtime state.
pub(crate) fn snapshot_entity(ent: &RuntimeEntity) -> EntitySimState {
    let mut state = BTreeMap::new();
    match &ent.kind {
        ClassState::Button {
            locked,
            pressed_count,
            ..
        } => {
            state.insert("locked".into(), json!(locked));
            state.insert("pressed_count".into(), json!(pressed_count));
        }
        ClassState::Door {
            open,
            locked,
            open_count,
            ..
        } => {
            state.insert("state".into(), json!(if *open { "open" } else { "closed" }));
            state.insert("locked".into(), json!(locked));
            state.insert("open_count".into(), json!(open_count));
        }
        ClassState::Relay {
            only_once,
            fired_once,
            trigger_count,
        } => {
            state.insert("only_once".into(), json!(only_once));
            state.insert("fired_once".into(), json!(fired_once));
            state.insert("trigger_count".into(), json!(trigger_count));
        }
        ClassState::Timer {
            refire_us,
            tick_count,
        } => {
            state.insert("refire_s".into(), json!((*refire_us as f64) / 1_000_000.0));
            state.insert("tick_count".into(), json!(tick_count));
        }
        ClassState::Branch { value } => {
            state.insert("value".into(), json!(value));
        }
        ClassState::MathCounter {
            value,
            min,
            max,
            hit_min,
            hit_max,
        } => {
            state.insert("value".into(), json!(value));
            state.insert("min".into(), json!(min));
            state.insert("max".into(), json!(max));
            state.insert("hit_min".into(), json!(hit_min));
            state.insert("hit_max".into(), json!(hit_max));
        }
        ClassState::Case {
            pick_count,
            last_case,
            ..
        } => {
            state.insert("pick_count".into(), json!(pick_count));
            if let Some(last) = last_case {
                state.insert("last_case".into(), json!(last));
            }
        }
        ClassState::Compare {
            value,
            compare_value,
            last_result,
        } => {
            state.insert("value".into(), json!(value));
            state.insert("compare_value".into(), json!(compare_value));
            if let Some(res) = last_result {
                state.insert("last_result".into(), json!(res));
            }
        }
        ClassState::Trigger {
            once,
            trigger_count,
        } => {
            state.insert("once".into(), json!(once));
            state.insert("trigger_count".into(), json!(trigger_count));
        }
        ClassState::Light { on, pattern } => {
            state.insert("on".into(), json!(on));
            if !pattern.is_empty() {
                state.insert("pattern".into(), json!(pattern));
            }
        }
        ClassState::CapPoint {
            owner_team,
            nf_enabled,
            imp_enabled,
            capture_count,
        } => {
            state.insert("owner_team".into(), json!(owner_team));
            state.insert("nf_enabled".into(), json!(nf_enabled));
            state.insert("imp_enabled".into(), json!(imp_enabled));
            state.insert("capture_count".into(), json!(capture_count));
        }
        ClassState::ResourcePoint { built_count } => {
            state.insert("built_count".into(), json!(built_count));
        }
        ClassState::EmpPlayerListener {
            team_num,
            alive_only,
            last_value,
        } => {
            state.insert("team_num".into(), json!(team_num));
            state.insert("alive_only".into(), json!(alive_only));
            if let Some(v) = last_value {
                state.insert("last_value".into(), json!(v));
            }
        }
        ClassState::EmpResearchListener {
            team_num,
            research_name,
            listen_mask,
            events_matched,
        } => {
            state.insert("team_num".into(), json!(team_num));
            state.insert("research_name".into(), json!(research_name));
            state.insert("listen_mask".into(), json!(listen_mask));
            state.insert("events_matched".into(), json!(events_matched));
        }
        ClassState::EmpResourceListener {
            team_num,
            last_value,
        }
        | ClassState::EmpTicketListener {
            team_num,
            last_value,
        } => {
            state.insert("team_num".into(), json!(team_num));
            if let Some(v) = last_value {
                state.insert("last_value".into(), json!(v));
            }
        }
        ClassState::EmpResourceDrain {
            team_num,
            drain_amount,
            drain_priority,
            resource_limit,
            total_collected,
            starved,
            limit_reached,
        } => {
            state.insert("team_num".into(), json!(team_num));
            state.insert("drain_amount".into(), json!(drain_amount));
            state.insert("drain_priority".into(), json!(drain_priority));
            state.insert("resource_limit".into(), json!(resource_limit));
            state.insert("total_collected".into(), json!(total_collected));
            state.insert("starved".into(), json!(starved));
            state.insert("limit_reached".into(), json!(limit_reached));
        }
        ClassState::Auto { fired, .. } => {
            state.insert("fired".into(), json!(fired));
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
            snapshot_secret_weapon(ent, &mut state);
        }
        ClassState::Generic => {}
    }

    if !ent.overrides.is_empty() {
        let map: serde_json::Map<String, Value> = ent
            .overrides
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        state.insert("overrides".into(), Value::Object(map));
    }

    EntitySimState {
        entity_id: ent.id.clone(),
        classname: ent.classname.clone(),
        targetname: ent.targetname.clone(),
        killed: ent.killed,
        disabled: ent.disabled,
        received_inputs: ent.received_inputs,
        fired_outputs: ent.fired_outputs,
        state,
    }
}
