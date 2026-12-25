//! Integration tests for Paket 7.1b True-Scale rules, naming budgets, and Propper++ backups.

use glam::DVec3;
use omni_map::{
    Block, Entity, MAX_PROPPER_ASSET_ID_LEN, MAX_STUDIOHDR_MODELNAME_LEN, PROP_BAKE_RECIPE_VERSION,
    PROP_SCALE_MAX, PROP_SCALE_MIN, PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY, PROPPER_SHA256_KEY,
    PropperCollisionMode, PropperSourceBackup, ScaleBakeOriginKind, build_propper_backup,
    build_propper_static_entity, compute_scaled_prop_cache_key, create_displacement_on_block,
    derive_propper_asset_id, is_identity_prop_scale, parse_entity_pending_scale,
    propper_model_path, propper_qc_modelname, quantize_prop_scale, restore_propper_blocks_world,
    scale_tag_for_model, scaled_prop_model_path, scaled_prop_qc_modelname, scaled_prop_variant_id,
    sha256_hex, validate_prop_scale,
};

const TEST_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const ALT_SHA: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

fn is_valid_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

#[test]
fn quantization_identity_fast_path_and_validation() {
    assert!(is_identity_prop_scale(1.0));
    assert!(is_identity_prop_scale(1.0 + 5e-7));
    assert!(!is_identity_prop_scale(1.05));
    assert!(!is_identity_prop_scale(f64::NAN));
    assert!(!is_identity_prop_scale(f64::INFINITY));

    assert_eq!(quantize_prop_scale(0.05).unwrap(), PROP_SCALE_MIN);
    assert_eq!(quantize_prop_scale(9.50).unwrap(), PROP_SCALE_MAX);
    assert_eq!(quantize_prop_scale(1.02).unwrap(), 1.0);
    assert_eq!(quantize_prop_scale(1.03).unwrap(), 1.05);
    assert_eq!(quantize_prop_scale(1.37).unwrap(), 1.35);
    assert_eq!(scale_tag_for_model(1.35).unwrap(), "s135");
    assert_eq!(scale_tag_for_model(0.25).unwrap(), "s025");
    assert_eq!(scale_tag_for_model(4.00).unwrap(), "s400");

    assert!(quantize_prop_scale(0.0).is_err());
    assert!(quantize_prop_scale(-1.0).is_err());
    assert!(quantize_prop_scale(f64::NAN).is_err());

    assert_eq!(validate_prop_scale(1.35, true).unwrap(), 1.35);
    assert!(validate_prop_scale(1.37, true).is_err());
    assert_eq!(validate_prop_scale(1.37, false).unwrap(), 1.35);
    assert!(validate_prop_scale(0.10, false).is_err());
    assert!(validate_prop_scale(5.00, false).is_err());
}

#[test]
fn deterministic_sha256_cache_keys_and_studiohdr_name_budget() {
    let custom_a = compute_scaled_prop_cache_key(
        ScaleBakeOriginKind::CustomMprefab,
        TEST_SHA,
        1.35,
        PROP_BAKE_RECIPE_VERSION,
    )
    .unwrap();
    let custom_b = compute_scaled_prop_cache_key(
        ScaleBakeOriginKind::CustomMprefab,
        TEST_SHA,
        1.37, // snaps to 1.35
        PROP_BAKE_RECIPE_VERSION,
    )
    .unwrap();
    let stock_a = compute_scaled_prop_cache_key(
        ScaleBakeOriginKind::StockVpkProp,
        TEST_SHA,
        1.35,
        PROP_BAKE_RECIPE_VERSION,
    )
    .unwrap();
    let custom_alt_sha = compute_scaled_prop_cache_key(
        ScaleBakeOriginKind::CustomMprefab,
        ALT_SHA,
        1.35,
        PROP_BAKE_RECIPE_VERSION,
    )
    .unwrap();
    let custom_v2 =
        compute_scaled_prop_cache_key(ScaleBakeOriginKind::CustomMprefab, TEST_SHA, 1.35, 2)
            .unwrap();

    assert_eq!(custom_a, custom_b);
    assert_ne!(custom_a, stock_a);
    assert_ne!(custom_a, custom_alt_sha);
    assert_ne!(custom_a, custom_v2);
    assert_eq!(
        custom_a,
        sha256_hex(format!("mapire:mprefab_scale:v1|{TEST_SHA}|1.35").as_bytes())
    );
    assert_eq!(
        stock_a,
        sha256_hex(format!("mapire:stock_prop_scale:v1|{TEST_SHA}|1.35").as_bytes())
    );
    assert!(
        compute_scaled_prop_cache_key(ScaleBakeOriginKind::CustomMprefab, "bad", 1.5, 1).is_err()
    );
    assert!(
        compute_scaled_prop_cache_key(ScaleBakeOriginKind::CustomMprefab, TEST_SHA, 1.5, 0)
            .is_err()
    );

    let long_custom = "northern_faction_mega_reinforced_fortress_gatehouse_wall_modular_01";
    let custom_vid = scaled_prop_variant_id(
        ScaleBakeOriginKind::CustomMprefab,
        long_custom,
        2.75,
        &custom_a,
    )
    .unwrap();
    let custom_qc = scaled_prop_qc_modelname(
        ScaleBakeOriginKind::CustomMprefab,
        long_custom,
        2.75,
        &custom_a,
    )
    .unwrap();
    let custom_path = scaled_prop_model_path(
        ScaleBakeOriginKind::CustomMprefab,
        long_custom,
        2.75,
        &custom_a,
    )
    .unwrap();
    assert!(!custom_vid.starts_with("sp_"));
    assert!(custom_path.starts_with("models/mapire_scaled/"));
    assert!(custom_path.ends_with(".mdl"));
    assert!(custom_path.is_ascii() && custom_path.len() <= MAX_STUDIOHDR_MODELNAME_LEN);
    assert_eq!(custom_path, format!("models/{custom_qc}"));

    let long_stock =
        "models/props_foliage/very_long_coastal_conifer_mountain_cluster_super_variant_99.mdl";
    let stock_vid = scaled_prop_variant_id(
        ScaleBakeOriginKind::StockVpkProp,
        long_stock,
        3.50,
        &stock_a,
    )
    .unwrap();
    let stock_path = scaled_prop_model_path(
        ScaleBakeOriginKind::StockVpkProp,
        long_stock,
        3.50,
        &stock_a,
    )
    .unwrap();
    assert!(stock_vid.starts_with("sp_"));
    assert!(stock_path.starts_with("models/mapire_scaled/sp_"));
    assert!(stock_path.is_ascii() && stock_path.len() <= MAX_STUDIOHDR_MODELNAME_LEN);

    let propper_id_a = derive_propper_asset_id(
        "Super_Long_Command_Bunker_Archway_Section_Alpha.vmf",
        "fp_alpha",
    );
    let propper_id_b = derive_propper_asset_id(
        "Super_Long_Command_Bunker_Archway_Section_Alpha.vmf",
        "fp_beta",
    );
    let propper_digit = derive_propper_asset_id("42_gate", "fp_gate");
    assert!(is_valid_id(&propper_id_a) && propper_id_a.len() <= MAX_PROPPER_ASSET_ID_LEN);
    assert!(is_valid_id(&propper_digit) && propper_digit.starts_with("p_"));
    assert_ne!(propper_id_a, propper_id_b);

    let p_qc = propper_qc_modelname(&propper_id_a).unwrap();
    let p_full = propper_model_path(&propper_id_a).unwrap();
    assert_eq!(p_full, format!("models/{p_qc}"));
    assert!(p_full.starts_with("models/omni_propper/"));
    assert!(p_full.is_ascii() && p_full.len() <= MAX_STUDIOHDR_MODELNAME_LEN);
    assert!(propper_model_path("this_id_is_definitely_far_too_long_for_mdl_name").is_err());
}

#[test]
fn parse_entity_pending_scale_handles_modelscale_and_uniformscale() {
    let mut e = Entity::point("p1", "prop_static").with_property("model", "models/props/crate.mdl");
    assert_eq!(parse_entity_pending_scale(&e), None);

    e.properties
        .insert("modelscale".to_owned(), "1.0".to_owned());
    assert_eq!(parse_entity_pending_scale(&e), None);

    e.properties
        .insert("uniformscale".to_owned(), "1.5".to_owned());
    assert_eq!(parse_entity_pending_scale(&e), Some(1.5));

    e.properties
        .insert("modelscale".to_owned(), "0.75".to_owned());
    assert_eq!(parse_entity_pending_scale(&e), Some(0.75));

    let dyn_ent = Entity::point("d1", "prop_dynamic").with_property("modelscale", "2.0");
    assert_eq!(parse_entity_pending_scale(&dyn_ent), None);
}

#[test]
fn propper_backup_roundtrip_move_and_yaw_90_preserves_volumes_and_bounds() {
    // Asymmetric L-shaped multi-brush structure so yaw = 90° is unambiguously verified.
    let mut pier_west = Block::from_aabb(
        "pier_west",
        DVec3::new(100.0, 200.0, 64.0),
        DVec3::new(164.0, 328.0, 192.0),
        "CONCRETE/CONCRETEWALL001A",
    )
    .unwrap();
    pier_west.vmf_solid_id = Some(42);
    let foot_east = Block::from_aabb(
        "foot_east",
        DVec3::new(164.0, 200.0, 64.0),
        DVec3::new(228.0, 264.0, 128.0),
        "CONCRETE/CONCRETEFLOOR001A",
    )
    .unwrap();
    let orig_vols: Vec<f64> = [&pier_west, &foot_east]
        .iter()
        .map(|b| b.validate().unwrap().volume)
        .collect();

    let prop_id = derive_propper_asset_id("bunker_corner", "v1_corner");
    let model_path = propper_model_path(&prop_id).unwrap();
    let backup = build_propper_backup(
        &prop_id,
        &model_path,
        "concrete",
        PropperCollisionMode::PerBrushConvexHulls,
        &[&pier_west, &foot_east],
    )
    .unwrap();

    // Expected anchor: ((100+228)/2, (200+328)/2, 64) = (164, 264, 64).
    assert_eq!(backup.anchor_hu, [164.0, 264.0, 64.0]);
    assert_eq!(backup.blocks_local.len(), 2);
    assert!(backup.blocks_local.iter().all(|b| b.vmf_solid_id.is_none()));

    // Verify serde JSON roundtrip preserves exact backup geometry.
    let json = serde_json::to_string(&backup).unwrap();
    let decoded: PropperSourceBackup = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, backup);

    let prop_ent = build_propper_static_entity(
        &prop_id,
        &model_path,
        backup.anchor_hu,
        backup.blocks_local.len(),
        true,
        TEST_SHA,
        "prop_bunker_1".to_owned(),
    );
    assert_eq!(prop_ent.classname, "prop_static");
    assert_eq!(
        prop_ent.properties.get("solid").map(String::as_str),
        Some("6")
    );
    assert_eq!(
        prop_ent.properties.get(PROPPER_ID_KEY).map(String::as_str),
        Some(prop_id.as_str())
    );
    assert_eq!(
        prop_ent
            .properties
            .get(PROPPER_BRUSH_COUNT_KEY)
            .map(String::as_str),
        Some("2")
    );
    assert_eq!(
        prop_ent
            .properties
            .get(PROPPER_SHA256_KEY)
            .map(String::as_str),
        Some(TEST_SHA)
    );

    // Move prop_static by +256 HU along X and rotate yaw = +90° around Z.
    let moved_origin = [
        backup.anchor_hu[0] + 256.0,
        backup.anchor_hu[1],
        backup.anchor_hu[2],
    ];
    let mut seq = 0u32;
    let restored = restore_propper_blocks_world(&decoded, moved_origin, [0.0, 90.0, 0.0], || {
        seq += 1;
        format!("restored_{seq}")
    });
    assert_eq!(restored.len(), 2);
    assert_eq!(restored[0].id, "restored_1");
    assert_eq!(restored[1].id, "restored_2");

    // Local pier_west: x in [-64, 0], y in [-64, 64], z in [0, 128]
    // After yaw +90° (x' = -y, y' = x): x in [-64, 64], y in [-64, 0], z in [0, 128]
    // Translated by (420, 264, 64): x in [356, 484], y in [200, 264], z in [64, 192].
    let b0 = restored[0].bounds().unwrap();
    assert!((b0.min - DVec3::new(356.0, 200.0, 64.0)).length() < 1e-3);
    assert!((b0.max - DVec3::new(484.0, 264.0, 192.0)).length() < 1e-3);

    // Local foot_east: x in [0, 64], y in [-64, 0], z in [0, 64]
    // After yaw +90°: x in [0, 64], y in [0, 64], z in [0, 64]
    // Translated by (420, 264, 64): x in [420, 484], y in [264, 328], z in [64, 128].
    let b1 = restored[1].bounds().unwrap();
    assert!((b1.min - DVec3::new(420.0, 264.0, 64.0)).length() < 1e-3);
    assert!((b1.max - DVec3::new(484.0, 328.0, 128.0)).length() < 1e-3);

    for (blk, expected_vol) in restored.iter().zip(orig_vols.iter()) {
        let vol = blk.validate().unwrap().volume;
        assert!((vol - expected_vol).abs() < 1.0);
    }
}

#[test]
fn propper_backup_rejects_displacement_blocks() {
    let mut disp_blk = Block::from_aabb(
        "terrain_patch",
        DVec3::ZERO,
        DVec3::new(256.0, 256.0, 64.0),
        "NATURE/BLENDGRASSDIRT01",
    )
    .unwrap();
    create_displacement_on_block(&mut disp_blk, &[], 2).unwrap();

    let err = build_propper_backup(
        "bad_disp",
        "models/omni_propper/bad_disp/bad_disp.mdl",
        "dirt",
        PropperCollisionMode::PerBrushConvexHulls,
        &[&disp_blk],
    )
    .unwrap_err();
    assert!(
        err.to_ascii_lowercase().contains("displacement"),
        "unexpected error: {err}"
    );
}
