use glam::DVec3;
use omni_map::{Entity, Map};

use crate::exec_motion::ballistic_throw;
use crate::{Command, CommandError, History, canonical_map_hash};

fn run(json: &str) -> Result<History, CommandError> {
    let cmd: Command = serde_json::from_str(json).unwrap();
    let again: Command = serde_json::from_str(&serde_json::to_string(&cmd).unwrap()).unwrap();
    assert_eq!(cmd, again);
    let start = History::new(Map::new());
    let (done, _) = start.apply(&[cmd])?;
    let (twin, _) = start.apply(&[again])?;
    let hash = canonical_map_hash(done.map());
    assert_eq!(hash, canonical_map_hash(twin.map()));
    let back = done.undo().unwrap();
    assert_eq!(
        canonical_map_hash(back.map()),
        canonical_map_hash(start.map())
    );
    assert_eq!(canonical_map_hash(back.redo().unwrap().map()), hash);
    Ok(done)
}

fn named<'a>(history: &'a History, name: &str) -> &'a Entity {
    let mut found = history.map().entities.iter();
    found
        .find(|e| e.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing `{name}`"))
}

#[test]
fn lift_runs_by_itself_and_slows_down_on_the_way_down() {
    let done = run(
        r#"{"cmd":"setup_lift","name":"lift","min":[-192,-192,0],"max":[192,192,24],"rise":512}"#,
    )
    .unwrap();
    assert_eq!(done.map().entities.len(), 4);
    let platform = named(&done, "lift");
    assert_eq!(platform.classname, "func_movelinear");
    assert_eq!(platform.blocks.len(), 1);
    assert_eq!(platform.properties["movedistance"], "512");
    assert_eq!(platform.connections[0].output, "OnFullyOpen");
    assert_eq!(platform.connections[0].target, "lift_down");
    let down = named(&done, "lift_down");
    assert_eq!(down.connections[0].input, "SetSpeed");
    assert_eq!(down.connections[0].parameter, "60");
    assert_eq!(down.connections[1].input, "Close");
}

#[test]
fn lift_can_wait_for_buttons_and_refuses_to_drop_vehicles() {
    let done = run(
        r#"{"cmd":"setup_lift","name":"lift","min":[0,0,0],"max":[64,64,16],"rise":128,"cycle_wait":0}"#,
    )
    .unwrap();
    assert_eq!(done.map().entities.len(), 3);
    assert!(named(&done, "lift").connections.is_empty());
    let too_fast = run(
        r#"{"cmd":"setup_lift","name":"lift","min":[0,0,0],"max":[64,64,16],"rise":128,"speed_down":140}"#,
    );
    assert!(too_fast.unwrap_err().to_string().contains("vehicles"));
}

#[test]
fn launch_pad_throws_exactly_onto_the_target() {
    let (from, to) = (DVec3::new(0.0, 0.0, 64.0), DVec3::new(900.0, -300.0, 320.0));
    let throw = ballistic_throw(from, to, 160.0);
    // Follow the flight until it comes down to the height of the target again.
    let (g, v) = (800.0, throw.velocity);
    let seconds = (v.z + (v.z * v.z - 2.0 * g * (to.z - from.z)).sqrt()) / g;
    let spot = from + v * seconds - DVec3::Z * (0.5 * g * seconds * seconds);
    assert!((spot - to).length() < 1e-6);
    assert!((throw.landing_speed - 505.964).abs() < 0.01);

    let done = run(
        r#"{"cmd":"setup_launch_pad","name":"geyser","origin":[0,0,64],"target":[900,-300,320],"sound":"ambient/water/water_splash1.wav"}"#,
    )
    .unwrap();
    let pad = named(&done, "geyser");
    assert_eq!(pad.properties["spawnflags"], "1");
    assert_eq!(pad.connections[0].target, "!activator");
    assert!(pad.connections[0].parameter.starts_with("basevelocity "));
    assert_eq!(pad.connections[1].target, "geyser_sound");
    assert_eq!(named(&done, "geyser_sound").classname, "ambient_generic");
}

#[test]
fn launch_pad_warns_about_landings_that_hurt() {
    let deep = r#"{"cmd":"setup_launch_pad","name":"pad","origin":[0,0,800],"target":[900,0,0]"#;
    let err = run(&format!("{deep}}}")).unwrap_err().to_string();
    assert!(err.contains("get hurt"), "{err}");
    assert!(run(&format!("{deep},\"allow_fall_damage\":true}}")).is_ok());
    let far = r#"{"cmd":"setup_launch_pad","name":"pad","origin":[0,0,0],"target":[30000,0,0]}"#;
    assert!(run(far).unwrap_err().to_string().contains("too far"));
}

#[test]
fn commander_switch_fires_a_relay_and_stays_standing() {
    let done = run(
        r#"{"cmd":"setup_commander_switch","name":"gate","origin":[10,20,30],"team":"nf","cooldown":20,"message":"Gate opened","actions":[{"target":"door","input":"Toggle"},{"target":"horn","input":"PlaySound","delay":1}]}"#,
    )
    .unwrap();
    // Switch, relay, two texts, filter, start, three owners, plates.
    assert_eq!(done.map().entities.len(), 10);
    let switch = named(&done, "gate");
    // A building that spawns scaled cannot be selected in the game.
    assert!(!switch.properties.contains_key("modelscale"));
    let grow = &named(&done, "gate_start").connections[0];
    assert_eq!(
        (grow.target.as_str(), grow.parameter.as_str()),
        ("gate", "modelscale 4")
    );
    assert_eq!(switch.classname, "emp_building_nf_eng_camera");
    assert_eq!(switch.properties["recycleGivesRefund"], "0");
    assert_eq!(switch.properties["damagefilter"], "gate_shield");
    let wires: Vec<_> = switch.connections.iter().collect();
    assert!(wires.iter().all(|c| c.output == "OnRecycleStart"));
    assert_eq!(
        (wires[0].target.as_str(), wires[0].input.as_str()),
        ("!self", "RecycleCancel")
    );
    assert_eq!(
        (wires[1].target.as_str(), wires[1].input.as_str()),
        ("gate_pressed", "Trigger")
    );
    let relay = named(&done, "gate_pressed");
    assert_eq!(relay.connections[1].input, "Enable");
    assert_eq!(relay.connections[1].delay, 20.0);
    let action = &relay.connections[2];
    assert_eq!(
        (action.target.as_str(), action.input.as_str()),
        ("door", "Toggle")
    );
    assert_eq!(relay.connections[3].delay, 1.0);
    assert_eq!(named(&done, "gate_text").properties["team"], "2");
}

#[test]
fn commander_switch_can_be_plain_and_needs_a_real_team() {
    let done = run(
        r#"{"cmd":"setup_commander_switch","name":"s","origin":[0,0,0],"team":"be","building":"armory","cooldown":0,"destructible":true,"label":""}"#,
    )
    .unwrap();
    assert_eq!(done.map().entities.len(), 5);
    assert!(named(&done, "s_pressed").connections.is_empty());
    assert_eq!(named(&done, "s").classname, "emp_building_imp_armory");
    assert!(!named(&done, "s").properties.contains_key("damagefilter"));
    let wrong = run(r#"{"cmd":"setup_commander_switch","name":"s","origin":[0,0,0],"team":"red"}"#);
    assert!(wrong.unwrap_err().to_string().contains("team"));
}

#[test]
fn commander_switch_follows_the_owner_of_a_flag() {
    let flag = r#"{"cmd":"object","classname":"emp_cap_point","name":"mid","origin":[0,0,0],"properties":{"targetname":"mid","pointNumber":"3","teamOwner":"0"}}"#;
    let switch = r#"{"cmd":"setup_commander_switch","name":"bridge","origin":[0,0,0],"flag":"3","message":"Bridge"}"#;
    let cmds: Vec<Command> = serde_json::from_str(&format!("[{flag},{switch}]")).unwrap();
    let (done, _) = History::new(Map::new()).apply(&cmds).unwrap();
    // Nobody owns the flag at the start, so nobody may press the switch.
    let start = named(&done, "bridge_start");
    let start = start.connections.iter().map(|c| c.target.as_str());
    assert!(start.eq(["bridge", "bridge_own_neutral"]));
    for (output, relay, team) in [
        ("OnImpCap", "bridge_own_be", "3"),
        ("OnNFCap", "bridge_own_nf", "2"),
        ("OnNeutral", "bridge_own_neutral", "0"),
    ] {
        let mut wires = named(&done, "mid").connections.iter();
        assert!(wires.any(|c| c.output == output && c.target == relay && c.input == "Trigger"));
        let relay = &named(&done, relay).connections;
        assert_eq!(
            (relay[0].input.as_str(), relay[0].parameter.as_str()),
            ("SetTeam", team)
        );
        assert_eq!(relay[1].parameter, format!("team {team}"));
    }
    let missing = run(r#"{"cmd":"setup_commander_switch","name":"s","origin":[0,0,0],"flag":"7"}"#);
    assert!(missing.unwrap_err().to_string().contains("flag"));
}

#[test]
fn commander_switch_can_look_like_any_model_or_prop() {
    let cmds: Vec<Command> = serde_json::from_str(
        r#"[{"cmd":"object","classname":"prop_static","name":"desk","origin":[100,0,0],"properties":{"model":"models/a.mdl","angles":"0 90 0"}},
            {"cmd":"setup_commander_switch","name":"one","team":"be","prop":"desk","building":"wall","label":"door button"},
            {"cmd":"setup_commander_switch","name":"two","team":"nf","origin":[0,0,0],"model":"models/b.mdl"}]"#,
    )
    .unwrap();
    let (done, _) = History::new(Map::new()).apply(&cmds).unwrap();
    let one = named(&done, "one");
    assert_eq!(one.classname, "emp_building_imp_wall");
    assert_eq!(one.properties["rendermode"], "10");
    // The wall starts at its origin, so its middle has to end up inside the prop.
    let middle = one.origin().unwrap() - glam::DVec3::new(228.0, 0.0, 0.0);
    assert!(middle.length() < 1e-6, "{middle}");
    assert_eq!(
        named(&done, "one_label").blocks.len(),
        4 * ("DOOR BUTTON".len() + 2)
    );
    assert_eq!(named(&done, "two_look").properties["model"], "models/b.mdl");
    let scaled = done
        .map()
        .entities
        .iter()
        .any(|e| e.name.as_deref() == Some("two_start"));
    assert!(!scaled, "an invisible building does not need to grow");
    for bad in [
        r#""model":"a.mdl","prop":"desk""#,
        r#""model":"a.mdl","size":3"#,
        r#""label":"tür""#,
        r#""label":"a label that is much too long to read""#,
    ] {
        let cmd = r#"{"cmd":"setup_commander_switch","name":"s","origin":[0,0,0],"team":"be",@}"#;
        assert!(run(&cmd.replace('@', bad)).is_err(), "{bad}");
    }
}

#[test]
fn commander_switch_links_selected_parts_and_names_the_nameless() {
    let cmds: Vec<Command> = serde_json::from_str(
        r#"[{"cmd":"block","name":"b1","min":[0,0,0],"max":[64,16,64]},
            {"cmd":"block","name":"b2","min":[64,0,0],"max":[128,16,64]},
            {"cmd":"tie_to_entity","targets":["b1"],"classname":"func_door","name":"gate"},
            {"cmd":"tie_to_entity","targets":["b2"],"classname":"func_door"},
            {"cmd":"object","classname":"info_target","name":"spot","origin":[0,0,0]}]"#,
    )
    .unwrap();
    let (made, _) = History::new(Map::new()).apply(&cmds).unwrap();
    let all = made.map().entities.iter();
    // Clicking a door in the view may select its brush instead of the entity.
    let picked: Vec<String> = all
        .map(|e| e.blocks.first().map_or(&e.id, |b| &b.id).clone())
        .collect();
    let links = crate::plan_commander_switch_links(made.map(), &picked, "sw");
    assert_eq!((links.actions.len(), links.skipped), (2, 1));
    assert!(links.actions.iter().all(|a| a.input == "Toggle"));
    let targets: Vec<_> = links.actions.iter().map(|a| a.target.as_str()).collect();
    assert_eq!(links.naming.len(), 1, "{targets:?}");
    assert!(targets.contains(&"gate") && targets.contains(&"sw_part1"));
    let (named_map, _) = made.apply(&links.naming).unwrap();
    let mut doors = named_map.map().entities.iter();
    assert!(doors.any(|e| {
        e.properties
            .get("targetname")
            .is_some_and(|n| n == "sw_part1")
    }));
}
