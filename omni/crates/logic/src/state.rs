use std::collections::BTreeMap;

use omni_map::Entity;

use crate::model::{entity_kv, entity_targetname};
use crate::sim_util::{parse_bool, parse_empires_team_num, parse_f64, parse_i32, secs_to_us};

/// Mutable internal state for one simulated Source/Empires entity.
#[derive(Debug, Clone)]
pub(crate) struct RuntimeEntity {
    pub entity_idx: usize,
    pub id: String,
    pub classname: String,
    pub classname_l: String,
    pub targetname: String,
    pub targetname_l: String,
    pub killed: bool,
    pub disabled: bool,
    pub received_inputs: u64,
    pub fired_outputs: u64,
    pub cancel_gen: u64,
    pub outputs: Vec<RuntimeConn>,
    pub overrides: BTreeMap<String, String>,
    pub kind: ClassState,
}

#[derive(Debug, Clone)]
pub(crate) struct RuntimeConn {
    pub output: String,
    pub output_l: String,
    pub target: String,
    pub input: String,
    pub parameter: String,
    pub delay_us: u64,
    /// `< 0` means infinite refires; `> 0` decrements down to `0` (exhausted).
    pub remaining: i32,
}

#[derive(Debug, Clone)]
pub(crate) enum ClassState {
    Button {
        locked: bool,
        wait_s: f64,
        pressed_count: u64,
    },
    Door {
        open: bool,
        locked: bool,
        wait_s: f64,
        open_count: u64,
    },
    Relay {
        only_once: bool,
        fired_once: bool,
        trigger_count: u64,
    },
    Timer {
        refire_us: u64,
        tick_count: u64,
    },
    Branch {
        value: bool,
    },
    MathCounter {
        value: f64,
        min: f64,
        max: f64,
        hit_min: bool,
        hit_max: bool,
    },
    Case {
        cases: Box<[Option<String>; 16]>,
        shuffle_bag: Vec<usize>,
        pick_count: u64,
        last_case: Option<String>,
    },
    Compare {
        value: f64,
        compare_value: f64,
        last_result: Option<String>,
    },
    Trigger {
        once: bool,
        trigger_count: u64,
    },
    Light {
        on: bool,
        pattern: String,
    },
    CapPoint {
        owner_team: i32,
        nf_enabled: bool,
        imp_enabled: bool,
        capture_count: u64,
    },
    ResourcePoint {
        built_count: u64,
    },
    EmpPlayerListener {
        team_num: i32,
        alive_only: bool,
        last_value: Option<i32>,
    },
    EmpResearchListener {
        team_num: i32,
        research_name: String,
        /// Bits: 0=completed, 1=cancelled, 2=begun, 3=paused, 4=resumed, 5=starved, 6=reverted.
        listen_mask: u8,
        events_matched: u64,
    },
    EmpResourceListener {
        team_num: i32,
        last_value: Option<i32>,
    },
    EmpTicketListener {
        team_num: i32,
        last_value: Option<i32>,
    },
    EmpResourceDrain {
        team_num: i32,
        drain_amount: f64,
        drain_priority: i32,
        resource_limit: i32,
        total_collected: f64,
        starved: bool,
        limit_reached: bool,
    },
    Auto {
        remove_on_fire: bool,
        fired: bool,
    },
    WaterLodControl {
        start_dist: f64,
        end_dist: f64,
    },
    TriggerPortal {
        remote_portal: String,
    },
    VPhysicsMotion {
        gravity_scale: f64,
        additional_air_density: f64,
        velocity_limit: f64,
        velocity_limit_delta: f64,
        linear_force: f64,
    },
    WaterAnalog {
        position: f64,
    },
    MomentaryRotButton {
        locked: bool,
        position: f64,
    },
    ColorCorrection,
    MaterialModifyControl {
        last_value: String,
    },
    MeasureMovement {
        target_scale: f64,
    },
    EmpEngMapObject {
        is_brush: bool,
        owner_team: i32,
    },
    Generic,
}

/// Side effects requested by an entity input handler for the simulator queue.
pub(crate) enum HandlerEffect {
    FireOutput {
        output: String,
        param: String,
    },
    ScheduleSelfInput {
        delay_us: u64,
        input: String,
    },
    ScheduleTimerTick {
        delay_us: u64,
    },
    BroadcastResearch {
        team_num: i32,
        event_kind: String,
        research_name: String,
    },
    CancelPending,
    Warning(String),
}

impl RuntimeEntity {
    pub(crate) fn from_map_entity(ent: &Entity, entity_idx: usize) -> Self {
        let cl = ent.classname.trim().to_ascii_lowercase();
        let tn = entity_targetname(ent);
        let tn_l = tn.to_ascii_lowercase();
        let sf = parse_i32(entity_kv(ent, "spawnflags"), 0);
        let start_disabled = parse_bool(entity_kv(ent, "startdisabled"), false);

        let (disabled, kind) = init_class_state(&cl, ent, sf, start_disabled);

        let outputs = ent
            .connections
            .iter()
            .map(|c| RuntimeConn {
                output: c.output.clone(),
                output_l: c.output.trim().to_ascii_lowercase(),
                target: c.target.clone(),
                input: c.input.clone(),
                parameter: c.parameter.clone(),
                delay_us: secs_to_us(c.delay.max(0.0)),
                remaining: if c.refire_count == 0 {
                    -1
                } else {
                    c.refire_count
                },
            })
            .collect();

        Self {
            entity_idx,
            id: ent.id.clone(),
            classname: ent.classname.clone(),
            classname_l: cl,
            targetname: tn,
            targetname_l: tn_l,
            killed: false,
            disabled,
            received_inputs: 0,
            fired_outputs: 0,
            cancel_gen: 0,
            outputs,
            overrides: BTreeMap::new(),
            kind,
        }
    }

    pub(crate) fn display_name(&self) -> String {
        if self.targetname.is_empty() {
            self.id.clone()
        } else {
            self.targetname.clone()
        }
    }
}

fn init_class_state(cl: &str, ent: &Entity, sf: i32, start_disabled: bool) -> (bool, ClassState) {
    match cl {
        "func_button" => (
            false,
            ClassState::Button {
                locked: (sf & 2048) != 0,
                wait_s: parse_f64(entity_kv(ent, "wait"), 3.0),
                pressed_count: 0,
            },
        ),
        "func_door" | "func_door_rotating" => (
            false,
            ClassState::Door {
                open: (sf & 1) != 0,
                locked: (sf & 2048) != 0,
                wait_s: parse_f64(entity_kv(ent, "wait"), 4.0),
                open_count: u64::from((sf & 1) != 0),
            },
        ),
        "logic_relay" => (
            start_disabled,
            ClassState::Relay {
                only_once: (sf & 1) != 0,
                fired_once: false,
                trigger_count: 0,
            },
        ),
        "logic_timer" => {
            let refire_s = parse_f64(entity_kv(ent, "refiretime"), 1.0).max(0.05);
            (
                start_disabled,
                ClassState::Timer {
                    refire_us: secs_to_us(refire_s),
                    tick_count: 0,
                },
            )
        }
        "logic_branch" => (
            false,
            ClassState::Branch {
                value: parse_bool(entity_kv(ent, "initialvalue"), false),
            },
        ),
        "math_counter" => (
            start_disabled,
            ClassState::MathCounter {
                value: parse_f64(entity_kv(ent, "startvalue"), 0.0),
                min: parse_f64(entity_kv(ent, "min"), 0.0),
                max: parse_f64(entity_kv(ent, "max"), 0.0),
                hit_min: false,
                hit_max: false,
            },
        ),
        "logic_case" => {
            let cases = Box::new(std::array::from_fn(|i| {
                let key = format!("case{:02}", i + 1);
                entity_kv(ent, &key).map(str::to_owned)
            }));
            (
                false,
                ClassState::Case {
                    cases,
                    shuffle_bag: Vec::new(),
                    pick_count: 0,
                    last_case: None,
                },
            )
        }
        "logic_compare" => (
            false,
            ClassState::Compare {
                value: parse_f64(entity_kv(ent, "initialvalue"), 0.0),
                compare_value: parse_f64(entity_kv(ent, "comparevalue"), 0.0),
                last_result: None,
            },
        ),
        "trigger_once" | "trigger_multiple" => (
            start_disabled,
            ClassState::Trigger {
                once: cl == "trigger_once",
                trigger_count: 0,
            },
        ),
        "light" | "light_spot" | "light_dynamic" => (
            false,
            ClassState::Light {
                on: (sf & 1) == 0,
                pattern: entity_kv(ent, "pattern").unwrap_or("").to_owned(),
            },
        ),
        "emp_cap_point" => (
            start_disabled,
            ClassState::CapPoint {
                owner_team: parse_i32(
                    entity_kv(ent, "teamowner").or_else(|| entity_kv(ent, "startingowner")),
                    0,
                ),
                // Per `empires.fgd`: `canNFCap` and `canImpCap` default to 0 (No).
                nf_enabled: parse_bool(entity_kv(ent, "cannfcap"), false),
                imp_enabled: parse_bool(entity_kv(ent, "canimpcap"), false),
                capture_count: 0,
            },
        ),
        "emp_resource_point" => (
            !parse_bool(entity_kv(ent, "enabled"), !start_disabled),
            ClassState::ResourcePoint { built_count: 0 },
        ),
        "emp_resource_point_prop"
        | "emp_vehicle_spawner"
        | "emp_vehicle_repair_brush"
        | "emp_vehicle_spawn_brush" => (
            !parse_bool(entity_kv(ent, "enabled"), !start_disabled),
            ClassState::Generic,
        ),
        "emp_info_player_imp" | "emp_info_player_nf" => (
            !parse_bool(entity_kv(ent, "spawnenabled"), false),
            ClassState::Generic,
        ),
        "emp_logic_playercount_listener" => (
            start_disabled,
            ClassState::EmpPlayerListener {
                team_num: parse_empires_team_num(entity_kv(ent, "teamnum"), 0),
                alive_only: parse_bool(entity_kv(ent, "aliveonly"), false),
                last_value: None,
            },
        ),
        "emp_logic_research_listener" => (
            start_disabled,
            ClassState::EmpResearchListener {
                team_num: parse_empires_team_num(entity_kv(ent, "teamnum"), 0),
                research_name: entity_kv(ent, "researchname")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("All")
                    .to_owned(),
                listen_mask: parse_research_mask(ent),
                events_matched: 0,
            },
        ),
        "emp_logic_resource_listener" => (
            start_disabled,
            ClassState::EmpResourceListener {
                team_num: parse_empires_team_num(entity_kv(ent, "teamnum"), 0),
                last_value: None,
            },
        ),
        "emp_logic_ticket_listener" => (
            start_disabled,
            ClassState::EmpTicketListener {
                team_num: parse_empires_team_num(entity_kv(ent, "teamnum"), 0),
                last_value: None,
            },
        ),
        "emp_logic_resource_drain" => (
            start_disabled,
            ClassState::EmpResourceDrain {
                team_num: parse_empires_team_num(entity_kv(ent, "teamnum"), 2),
                drain_amount: parse_f64(entity_kv(ent, "drainamount"), 1.0).max(0.0),
                drain_priority: parse_i32(entity_kv(ent, "drainpriority"), 1),
                resource_limit: parse_i32(entity_kv(ent, "resourcelimit"), -1),
                total_collected: 0.0,
                starved: false,
                limit_reached: false,
            },
        ),
        "logic_auto" => (
            false,
            ClassState::Auto {
                remove_on_fire: (sf & 1) != 0,
                fired: false,
            },
        ),
        _ => crate::handlers_secret_weapons::init_secret_weapon_state(cl, ent, sf, start_disabled)
            .unwrap_or((start_disabled, ClassState::Generic)),
    }
}

fn parse_research_mask(ent: &Entity) -> u8 {
    let flags: [(&str, u8, bool); 7] = [
        ("listenforcompleted", 1 << 0, true),
        ("listenforcancelled", 1 << 1, false),
        ("listenforbegun", 1 << 2, false),
        ("listenforpaused", 1 << 3, false),
        ("listenforresumed", 1 << 4, false),
        ("listenforstarved", 1 << 5, false),
        ("listenforreverted", 1 << 6, false),
    ];
    let mut mask = 0u8;
    for (key, bit, default) in flags {
        if parse_bool(entity_kv(ent, key), default) {
            mask |= bit;
        }
    }
    mask
}
