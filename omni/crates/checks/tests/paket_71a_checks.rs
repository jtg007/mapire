//! Integration tests for Phase 7, Paket 7.1a `.mprefab` Guardian checks (`omni-checks`).

use glam::DVec3;
use omni_checks::{Severity, check_mprefab_rules, run_all_checks};
use omni_map::{
    Block, EditorMeta, Entity, MPREFAB_ID_KEY, MPREFAB_INST_KEY, MPREFAB_ROLE_KEY,
    MPREFAB_ROLE_VIS_SEALER, Map,
};

fn tagged_sealer_block(id: &str, lo: DVec3, hi: DVec3) -> Block {
    let mut blk = Block::from_aabb(id, lo, hi, "TOOLS/TOOLSNODRAW").expect("valid box");
    let mut meta = EditorMeta::default();
    meta.extra_properties
        .insert(MPREFAB_ID_KEY.to_owned(), "nf_wall_01".to_owned());
    meta.extra_properties
        .insert(MPREFAB_INST_KEY.to_owned(), "mp_001".to_owned());
    meta.extra_properties.insert(
        MPREFAB_ROLE_KEY.to_owned(),
        MPREFAB_ROLE_VIS_SEALER.to_owned(),
    );
    blk.editor_meta = Some(meta);
    blk
}

#[test]
fn clean_mprefab_and_16hu_vis_sealer_pass_both_checks() {
    let mut map = Map::sealed_test_room().expect("sealed room");
    map.blocks.push(tagged_sealer_block(
        "vis_ok",
        DVec3::new(32.0, 32.0, 0.0),
        DVec3::new(96.0, 64.0, 128.0),
    ));
    map.entities.push(
        Entity::point("mp_001", "prop_static")
            .with_property("model", "models/mapire_custom/nf_wall_01/nf_wall_01.mdl")
            .with_property("origin", "64 48 0")
            .with_property(MPREFAB_ID_KEY, "nf_wall_01")
            .with_property(MPREFAB_INST_KEY, "mp_001"),
    );

    let findings = check_mprefab_rules(&map);
    assert!(
        findings.is_empty(),
        "expected clean checks, got {findings:?}"
    );
}

#[test]
fn model_path_budget_fires_on_long_uppercase_or_backslash_paths() {
    let mut map = Map::sealed_test_room().expect("sealed room");
    // 71 bytes (> 63 byte studiohdr_t.name[64] limit)
    map.entities.push(
        Entity::point("mp_long", "prop_static")
            .with_property(
                "model",
                "models/mapire_custom/extremely_long_asset_id_01/extremely_long_asset_id_01.mdl",
            )
            .with_property("origin", "64 64 0")
            .with_property(MPREFAB_ID_KEY, "extremely_long_asset_id_01"),
    );
    map.entities.push(
        Entity::point("mp_slash", "prop_static")
            .with_property("model", "models\\mapire_custom\\Wall_01\\wall_01.mdl")
            .with_property("origin", "128 64 0")
            .with_property(MPREFAB_ID_KEY, "wall_01"),
    );

    let report = run_all_checks(&map);
    let budget: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.code == "mprefab_model_path_budget")
        .collect();
    assert_eq!(budget.len(), 2);
    assert!(budget.iter().all(|f| f.severity == Severity::Error));
    assert!(budget.iter().any(|f| f.target_ids == vec!["mp_long"]));
    assert!(budget.iter().any(|f| f.target_ids == vec!["mp_slash"]));
}

#[test]
fn vis_sealer_off_grid_and_thin_fire_warnings() {
    let mut map = Map::sealed_test_room().expect("sealed room");
    map.blocks.push(tagged_sealer_block(
        "vis_offgrid",
        DVec3::new(35.0, 32.0, 0.0),
        DVec3::new(99.0, 64.0, 128.0),
    ));
    map.blocks.push(tagged_sealer_block(
        "vis_thin",
        DVec3::new(128.0, 32.0, 0.0),
        DVec3::new(136.0, 64.0, 128.0),
    ));

    let report = run_all_checks(&map);
    let hits: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.code == "mprefab_vis_sealer_off_grid")
        .collect();
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().all(|f| f.severity == Severity::Warning));
    assert!(
        hits.iter()
            .any(|f| f.target_ids == vec!["vis_offgrid"] && f.fix.is_some())
    );
    assert!(hits.iter().any(|f| {
        f.target_ids == vec!["vis_thin"]
            && f.message_en.contains("thinner than 16 HU")
            && f.fix.is_none()
    }));
}
