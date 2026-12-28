//! Which team may capture a flag, and what the game does when nobody has said so.

use omni_checks::{CheckReport, Severity, run_all_checks};
use omni_map::{Entity, IoConnection, Map};

fn has_code(report: &CheckReport, code: &str) -> bool {
    report.findings.iter().any(|f| f.code == code)
}

/// Seen in the game: a flag that names no team is never captured, however long you stand there.
#[test]
fn a_flag_that_names_no_team_is_an_error_unless_the_map_allows_a_team_later() {
    let flag = |props: &[(&str, &str)]| {
        let mut cap = Entity::point("cp", "emp_cap_point")
            .with_property("targetname", "centre_flag")
            .with_property("pointNumber", "1")
            .with_property("playersRequiredNF", "1")
            .with_property("playersRequiredImp", "1");
        for (key, value) in props {
            cap = cap.with_property(*key, *value);
        }
        let mut map = Map::sealed_test_room().unwrap();
        map.entities.push(cap);
        map
    };
    let silent = flag(&[]);
    let rep = run_all_checks(&silent);
    let mut found = rep.findings.iter();
    let found = found
        .find(|f| f.code == "cap_point_without_teams")
        .expect("a silent flag is reported");
    assert_eq!(found.severity, Severity::Error);
    assert!(found.fix.is_some());
    assert!(!has_code(&rep, "cap_point_uncapturable"));

    // Only one team, or a closed flag on purpose: the author has decided.
    let one = run_all_checks(&flag(&[("canNFCap", "1")]));
    assert!(
        !has_code(&one, "cap_point_without_teams") && !has_code(&one, "cap_point_uncapturable")
    );
    let closed = flag(&[("canNFCap", "0"), ("canImpCap", "0")]);
    let rep = run_all_checks(&closed);
    assert!(has_code(&rep, "cap_point_uncapturable") && !has_code(&rep, "cap_point_without_teams"));

    // A later stage of the round opens it.
    for mut map in [silent, closed] {
        let mut gate = Entity::point("gate", "logic_relay").with_property("targetname", "gate");
        gate.connections.push(IoConnection {
            output: "OnTrigger".to_owned(),
            target: "centre_*".to_owned(),
            input: "InputNFEnable".to_owned(),
            parameter: String::new(),
            delay: 0.0,
            refire_count: -1,
        });
        map.entities.push(gate);
        let rep = run_all_checks(&map);
        assert!(!has_code(&rep, "cap_point_uncapturable"));
        assert!(!has_code(&rep, "cap_point_without_teams"));
    }
}
