//! Integration tests for Paket 7.1b True-Scale rebake & Propper++ model path checks.

use omni_checks::{Severity, check_prop_bake_rules, run_all_checks};
use omni_map::{Entity, Map, PROPPER_ID_KEY, SCALE_SOURCE_MODEL_KEY};

#[test]
fn scaled_static_prop_warns_until_true_scale_rebaked() {
    let mut map = Map::sealed_test_room().unwrap();
    map.entities.push(
        Entity::point("crate_scaled", "prop_static")
            .with_property("origin", "128 128 16")
            .with_property("model", "models/props_junk/wood_crate001a.mdl")
            .with_property("modelscale", "1.5"),
    );

    let report = run_all_checks(&map);
    let hits: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.code == "scaled_static_prop_needs_rebake")
        .collect();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].severity, Severity::Warning);
    assert_eq!(hits[0].target_ids, vec!["crate_scaled"]);

    // Replacing model with baked path and clearing modelscale removes the warning.
    let prop = map
        .entities
        .iter_mut()
        .find(|e| e.id == "crate_scaled")
        .unwrap();
    prop.properties.remove("modelscale");
    prop.properties.insert(
        "model".to_owned(),
        "models/mapire_scaled/sp_wood_crate_s150_0123456789.mdl".to_owned(),
    );

    let findings = check_prop_bake_rules(&map);
    assert!(findings.is_empty(), "unexpected findings: {findings:?}");
}

#[test]
fn propper_and_scaled_model_path_budget_catches_overflow_uppercase_and_backslash() {
    let mut map = Map::new();
    map.entities.push(
        Entity::point("propper_long", "prop_static")
            .with_property(PROPPER_ID_KEY, "wall_long")
            .with_property(
                "model",
                "models/omni_propper/this_path_is_definitely_way_over_the_sixty_three_byte_limit/x.mdl",
            ),
    );
    map.entities.push(
        Entity::point("scaled_bad_fmt", "prop_static").with_property(
            "model",
            "models\\mapire_scaled\\SP_Crate_S150_0123456789.mdl",
        ),
    );
    map.entities.push(
        Entity::point("propper_ok", "prop_static")
            .with_property(PROPPER_ID_KEY, "wall_ok")
            .with_property(
                "model",
                "models/omni_propper/wall_ok_1a2b3c/wall_ok_1a2b3c.mdl",
            ),
    );

    let findings = check_prop_bake_rules(&map);
    let budget: Vec<_> = findings
        .iter()
        .filter(|f| f.code == "propper_model_path_budget")
        .collect();
    assert_eq!(budget.len(), 2);
    assert!(budget.iter().all(|f| f.severity == Severity::Error));
    assert_eq!(budget[0].target_ids, vec!["propper_long"]);
    assert_eq!(budget[1].target_ids, vec!["scaled_bad_fmt"]);
    assert!(budget[1].message_en.contains("backslash"));
    assert!(budget[1].message_en.contains("uppercase"));
}

#[test]
fn scaled_foliage_prop_still_requires_vrad_flags_via_source_model() {
    let mut map = Map::sealed_test_room().unwrap();
    map.entities.push(
        Entity::point("fir_scaled", "prop_static")
            .with_property("origin", "128 128 16")
            .with_property(
                "model",
                "models/mapire_scaled/sp_rappe_fir01_skybox_s135_0123456789.mdl",
            )
            .with_property(
                SCALE_SOURCE_MODEL_KEY,
                "models/custom/rappe/props_foliage/trees/rappe_fir01_skybox.mdl",
            )
            .with_property("fademaxdist", "6500"),
    );

    let report = run_all_checks(&map);
    let hits: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.code == "foliage_missing_vrad_flags")
        .collect();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].target_ids, vec!["fir_scaled"]);

    let prop = map
        .entities
        .iter_mut()
        .find(|e| e.id == "fir_scaled")
        .unwrap();
    prop.properties
        .insert("disableselfshadowing".to_owned(), "1".to_owned());
    prop.properties
        .insert("ignorenormals".to_owned(), "1".to_owned());

    let after = run_all_checks(&map);
    assert!(
        !after
            .findings
            .iter()
            .any(|f| f.code == "foliage_missing_vrad_flags")
    );
}
