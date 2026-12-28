//! Maps for soldiers alone, with flags and without commanders.

use omni_checks::run_all_checks;
use omni_map::{Entity, Map};

fn missing(map: &Map) -> Vec<String> {
    let report = run_all_checks(map);
    let codes = report.findings.into_iter().map(|f| f.code);
    codes
        .filter(|c| c.starts_with("missing_required_"))
        .collect()
}

#[test]
fn a_map_for_soldiers_alone_needs_no_commander() {
    let mut map = Map::new();
    for class in [
        "emp_info_params",
        "emp_info_map_overview",
        "light_environment",
    ] {
        map.entities.push(Entity::point(class, class));
    }
    for i in 0..4 {
        for class in ["emp_info_player_nf", "emp_info_player_imp"] {
            map.entities
                .push(Entity::point(format!("{class}_{i}"), class));
        }
    }
    assert!(missing(&map).len() >= 8, "without flags it is unfinished");
    map.entities.push(Entity::point("flag", "emp_cap_point"));
    assert!(missing(&map).is_empty(), "{:?}", missing(&map));
    map.entities
        .push(Entity::point("commander", "emp_nf_commander"));
    assert!(missing(&map).contains(&"missing_required_emp_imp_commander".to_owned()));
}

/// The tighter limit for objects keeps room for vehicles, which soldiers alone never build.
#[test]
fn a_map_for_soldiers_alone_keeps_no_room_for_vehicles() {
    let mut map = Map::new();
    for i in 0..400 {
        map.entities
            .push(Entity::point(format!("relay_{i}"), "logic_relay"));
    }
    let told = |map: &Map| {
        let found = run_all_checks(map).findings;
        found.iter().any(|f| f.code == "edicts_high_for_vehicles")
    };
    assert!(told(&map));
    for class in ["emp_info_player_nf", "emp_info_player_imp", "emp_cap_point"] {
        map.entities.push(Entity::point(class, class));
    }
    assert!(!told(&map));
    map.entities
        .push(Entity::point("commander", "emp_nf_commander"));
    assert!(told(&map));
}
