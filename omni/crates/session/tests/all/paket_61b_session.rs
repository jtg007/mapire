//! Paket 6.1b integration tests for `omni-session`:
//! all 57 Empires 2.39 `emp_*` templates pass FGD checks, atomic 1-click guardian auto-fixes
//! (`RestrictBuildableRoofs` + `SyncBiomeCamoSkin`) revert cleanly in 1 undo step, and `describe`
//! documents all 3 new commands with valid serde examples.

use std::collections::BTreeMap;

use omni_session::{
    BlockSpec, Command, DescribeKind, EMPIRES_ENTITY_TEMPLATES, PositionSpec, Session,
    canonical_map_hash, describe_topic, parse_commands_json,
};
use serde_json::Value;

fn box_cmd(name: &str, min: [f64; 3], max: [f64; 3], material: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(min[0], min[1], min[2]),
            max: PositionSpec::absolute(max[0], max[1], max[2]),
            material: Some(material.to_owned()),
        },
    }
}

#[test]
fn all_57_empires_templates_place_cleanly_with_zero_fgd_errors() {
    assert_eq!(EMPIRES_ENTITY_TEMPLATES.len(), 57);
    let solid_count = EMPIRES_ENTITY_TEMPLATES
        .iter()
        .filter(|t| t.is_solid)
        .count();
    let point_count = EMPIRES_ENTITY_TEMPLATES.len() - solid_count;
    assert_eq!(point_count, 48);
    assert_eq!(solid_count, 9);

    let mut sess = Session::new_from_commands(&[]).expect("empty session");
    let mut placed_ids = Vec::new();
    for (idx, tmpl) in EMPIRES_ENTITY_TEMPLATES.iter().enumerate() {
        let x = ((idx % 8) as f64) * 1024.0;
        let y = ((idx / 8) as f64) * 1024.0;
        let outcome = sess
            .apply(&[Command::PlaceEmpiresTemplate {
                classname: tmpl.classname.to_owned(),
                origin: PositionSpec::absolute(x, y, 0.0),
                yaw_deg: 0.0,
                with_mine_restrict: true,
            }])
            .unwrap_or_else(|err| panic!("failed placing `{}`: {err}", tmpl.classname));
        assert!(
            !outcome.created_ids.is_empty(),
            "template `{}` created no entities",
            tmpl.classname
        );
        placed_ids.extend(outcome.created_ids);
    }

    let report = sess.run_checks();
    let forbidden = [
        "fgd_unknown_key",
        "SOLID_CLASS_WITHOUT_SOLIDS",
        "eng_brush_solidonspawn_trap",
        "vehicle_brush_inert_trap",
        "vf_missing_mine_restrict",
    ];
    let bad: Vec<_> = report
        .findings
        .iter()
        .filter(|f| {
            forbidden.iter().any(|c| f.code.eq_ignore_ascii_case(c))
                && (f.target_ids.is_empty()
                    || f.target_ids.iter().any(|id| placed_ids.contains(id)))
        })
        .collect();
    assert!(
        bad.is_empty(),
        "unexpected FGD/trap findings on placed templates: {bad:#?}"
    );
}

#[test]
fn guardian_autofix_restricts_buildable_roof_and_syncs_camo_skin_in_one_undo_step() {
    let mut sess = Session::new_from_commands(&[
        box_cmd(
            "floor",
            [-2048.0, -2048.0, -64.0],
            [2048.0, 2048.0, 0.0],
            "DEV/DEV_MEASUREGENERIC01B",
        ),
        box_cmd(
            "bunker_roof",
            [-256.0, -256.0, 160.0],
            [256.0, 256.0, 192.0],
            "CONCRETE/CONCRETEFLOOR001A",
        ),
        box_cmd(
            "snow_patch",
            [512.0, -512.0, -64.0],
            [1536.0, 512.0, 0.0],
            "NATURE/SNOWFLOOR001A",
        ),
        Command::CreateDisplacement {
            targets: vec!["snow_patch".to_owned()],
            face_indices: Vec::new(),
            power: 2,
        },
        Command::Object {
            name: Some("map_params".to_owned()),
            classname: "emp_info_params".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 64.0)),
            properties: BTreeMap::from([
                ("AllowedTeams".to_owned(), "0".to_owned()),
                ("Skin".to_owned(), "0".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .expect("build roof + snow scene");

    let initial_codes: Vec<String> = sess
        .run_checks()
        .findings
        .into_iter()
        .map(|f| f.code)
        .collect();
    assert!(
        initial_codes.contains(&"unrestricted_buildable_roof".to_owned()),
        "expected unrestricted_buildable_roof in {initial_codes:?}"
    );
    assert!(
        initial_codes.contains(&"camo_skin_biome_mismatch".to_owned()),
        "expected camo_skin_biome_mismatch in {initial_codes:?}"
    );

    let hash_before = canonical_map_hash(sess.map());
    let undo_before = sess.history().undo_len();

    let summary = sess
        .apply_suggested_fixes(None)
        .expect("apply suggested fixes");
    assert!(
        summary
            .applied_codes
            .contains(&"unrestricted_buildable_roof".to_owned()),
        "applied_codes missing unrestricted_buildable_roof: {summary:?}"
    );
    assert!(
        summary
            .applied_codes
            .contains(&"camo_skin_biome_mismatch".to_owned()),
        "applied_codes missing camo_skin_biome_mismatch: {summary:?}"
    );
    assert_eq!(summary.undo_depth, undo_before + 1);

    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("emp_comm_restrict") && !e.blocks.is_empty()),
        "expected emp_comm_restrict brush entity after auto-fix"
    );
    let params = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("emp_info_params"))
        .expect("emp_info_params");
    assert_eq!(params.properties.get("Skin").map(String::as_str), Some("2"));

    let after_codes: Vec<String> = sess
        .run_checks()
        .findings
        .into_iter()
        .map(|f| f.code)
        .collect();
    assert!(
        !after_codes.contains(&"unrestricted_buildable_roof".to_owned()),
        "unrestricted_buildable_roof persisted: {after_codes:?}"
    );
    assert!(
        !after_codes.contains(&"camo_skin_biome_mismatch".to_owned()),
        "camo_skin_biome_mismatch persisted: {after_codes:?}"
    );

    sess.undo().expect("1-step undo");
    assert_eq!(canonical_map_hash(sess.map()), hash_before);
}

#[test]
fn describe_covers_paket_61b_commands() {
    let expected = [
        "place_empires_template",
        "restrict_buildable_roofs",
        "sync_biome_camo_skin",
    ];
    let all = describe_topic(DescribeKind::Command, "all").expect("describe all");
    for name in expected {
        assert!(
            all.topics.iter().any(|t| t == name),
            "command `all` missing `{name}`"
        );
        let doc = describe_topic(DescribeKind::Command, name)
            .unwrap_or_else(|err| panic!("describe `{name}` failed: {err}"));
        assert_eq!(doc.kind, "command");
        assert_eq!(doc.name, name);
        assert!(!doc.summary.is_empty());
        let ex = doc.example.expect("example json");
        let parsed = parse_commands_json(&Value::Array(vec![ex]))
            .unwrap_or_else(|err| panic!("example for `{name}` failed to parse: {err}"));
        assert_eq!(parsed.len(), 1);
    }
}
