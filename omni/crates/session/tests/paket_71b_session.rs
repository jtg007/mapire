//! Integration tests for Phase 7 Paket 7.1b `omni-session`:
//! 1. End-to-end Propper++ `bake_brushes_to_prop_offlock` -> `BakeBrushesToProp` ->
//!    `AssetCatalog` MDL/PHY (`3` hulls) -> `save_as` migrates `.mdl`/`.phy`/`.vmt`/`.blocks.json`
//!    -> reopen -> `load_propper_backup_for_entity` -> `UnbakePropToBrushes`.
//! 2. End-to-end True-Scale `bake_all_pending_scaled_props_offlock` (`1.40x`, deduplicated) ->
//!    `ApplyScaledPropBake` -> `scaled_static_prop_needs_rebake` clears -> SHA-256 cache hit ->
//!    `Session::describe` documents all 3 Paket 7.1b commands.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_session::{
    ApplyScaledPropBakeCmd, BakeBrushesToPropCmd, BlockSpec, Command, DescribeKind, PROPPER_ID_KEY,
    PlaceMprefabCmd, PositionSpec, PropperCollisionMode, ScaleBakeOriginKind, ScaleCacheStatus,
    Session, UnbakePropToBrushesCmd, bake_all_pending_scaled_props_offlock,
    bake_brushes_to_prop_offlock, bake_scaled_prop_offlock, collect_scaled_prop_candidates,
    describe_topic, discover_empires_game_dir, discover_studiomdl_summary, global_asset_catalog,
    inspect_scale_bake_cache_status, load_propper_backup_for_entity, propper_backup_path,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static CATALOG_LOCK: Mutex<()> = Mutex::new(());

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("omni_71b_sess_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn box_spec(min: [f64; 3], max: [f64; 3], mat: &str) -> BlockSpec {
    BlockSpec::Box {
        origin: PositionSpec::absolute(min[0], min[1], min[2]),
        size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]],
        material: Some(mat.to_owned()),
    }
}

fn dist_bundle(name: &str) -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../mapire-asset-forge/dist")
        .join(name);
    p.is_file().then_some(p)
}

#[test]
fn propper_bake_migrate_reopen_and_unbake_roundtrip() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let game_dir = discover_empires_game_dir();
    if discover_studiomdl_summary(game_dir.as_deref()).is_none() {
        eprintln!("SKIP propper_bake_migrate_reopen_and_unbake_roundtrip: studiomdl++ missing");
        return;
    }

    let tmp = TempDir::new("propper_e2e");
    let proj_a = tmp.path().join("proj_a.mapire");
    let proj_b = tmp.path().join("proj_b.mapire");

    let mut sess = Session::new_in(&proj_a).unwrap();
    let created = sess
        .apply(&[
            Command::Block {
                name: Some("pier_l".to_owned()),
                shape: box_spec(
                    [-192.0, -64.0, 0.0],
                    [-64.0, 64.0, 192.0],
                    "DEV/DEV_MEASUREWALL01A",
                ),
            },
            Command::Block {
                name: Some("pier_r".to_owned()),
                shape: box_spec(
                    [64.0, -64.0, 0.0],
                    [192.0, 64.0, 192.0],
                    "DEV/DEV_MEASUREWALL01A",
                ),
            },
            Command::Block {
                name: Some("lintel".to_owned()),
                shape: box_spec(
                    [-192.0, -64.0, 192.0],
                    [192.0, 64.0, 256.0],
                    "DEV/DEV_MEASUREWALL01A",
                ),
            },
        ])
        .unwrap();
    let block_ids = created.created_ids;
    let blocks = sess.map().blocks.clone();
    assert_eq!(blocks.len(), 3);

    let staging_a = sess.asset_staging_root();
    let baked = bake_brushes_to_prop_offlock(
        blocks,
        "Bunker Arch",
        "concrete",
        PropperCollisionMode::PerBrushConvexHulls,
        &staging_a,
        game_dir.as_deref(),
    )
    .expect("bake_brushes_to_prop_offlock");
    assert_eq!(baked.hull_count, 3);
    assert!(baked.has_phy);
    assert!(baked.wrapper_vmt_count >= 1);

    let applied = sess
        .apply(&[Command::BakeBrushesToProp(Box::new(BakeBrushesToPropCmd {
            block_ids,
            prop_id: baked.prop_id.clone(),
            model_path: baked.model_path.clone(),
            anchor_hu: baked.anchor_hu,
            solid: baked.has_phy,
            source_sha256: baked.source_sha256.clone(),
        }))])
        .unwrap();
    assert_eq!(applied.created_ids, vec!["propper_001".to_owned()]);
    assert_eq!(applied.selection, vec!["propper_001".to_owned()]);
    assert!(sess.map().blocks.is_empty());

    // Live AssetCatalog resolves compiled .mdl AND 3 convex .phy hulls.
    let cat = global_asset_catalog();
    assert!(cat.inspect_model(&baked.model_path).is_some());
    let phy = cat
        .load_model_phy(&baked.model_path)
        .expect("compiled Propper .phy must resolve in AssetCatalog");
    assert_eq!(phy.hulls.len(), 3);

    // Save As migrates .mdl, .phy, wrapper .vmt(s), AND ../propper/<prop_id>.blocks.json.
    sess.save_as(&proj_b).unwrap();
    drop(sess);
    let _ = fs::remove_dir_all(&proj_a);

    let staging_b = proj_b.join(".omni_assets").join("game");
    let stem = baked.model_path.strip_suffix(".mdl").unwrap();
    assert!(staging_b.join(format!("{stem}.mdl")).is_file());
    assert!(staging_b.join(format!("{stem}.phy")).is_file());
    let vmt_dir = staging_b
        .join("materials/models/omni_propper")
        .join(&baked.prop_id);
    assert!(
        fs::read_dir(&vmt_dir)
            .unwrap()
            .flatten()
            .any(|e| e.path().extension().is_some_and(|x| x == "vmt")),
        "wrapper .vmt must be migrated into proj_b"
    );
    assert!(propper_backup_path(&staging_b, &baked.prop_id).is_file());

    let mut reopened = Session::open(&proj_b).unwrap();
    let ent = reopened
        .map()
        .entities
        .iter()
        .find(|e| e.id == "propper_001")
        .unwrap()
        .clone();
    assert_eq!(ent.properties.get(PROPPER_ID_KEY).unwrap(), &baked.prop_id);
    let backup = load_propper_backup_for_entity(&reopened.asset_staging_root(), &ent)
        .expect("load migrated backup");

    let unbaked = reopened
        .apply(&[Command::UnbakePropToBrushes(Box::new(
            UnbakePropToBrushesCmd {
                entity_id: "propper_001".to_owned(),
                backup,
            },
        ))])
        .unwrap();
    assert_eq!(unbaked.created_ids.len(), 3);
    assert_eq!(unbaked.selection.len(), 3);
    assert!(reopened.map().entities.is_empty());
    assert_eq!(reopened.map().blocks.len(), 3);
}

#[test]
fn true_scale_dedup_guardian_clear_cache_hit_and_describe() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let game_dir = discover_empires_game_dir();
    if discover_studiomdl_summary(game_dir.as_deref()).is_none() {
        eprintln!(
            "SKIP true_scale_dedup_guardian_clear_cache_hit_and_describe: studiomdl++ missing"
        );
        return;
    }
    let Some(bundle_path) = dist_bundle("arch_bunker_demo.mprefab")
        .or_else(|| dist_bundle("be_fortress_portal_01.mprefab"))
    else {
        eprintln!("SKIP true_scale_dedup_guardian_clear_cache_hit_and_describe: no dist .mprefab");
        return;
    };

    let tmp = TempDir::new("scale_e2e");
    let proj_a = tmp.path().join("scale_a.mapire");
    let proj_b = tmp.path().join("scale_b.mapire");
    let cache_root = tmp.path().join("cache");

    let mut sess = Session::new_in(&proj_a).unwrap();
    let staged = sess.stage_mprefab_bundle(&bundle_path).unwrap();

    // Place 2 identical instances scaled to 1.40x.
    sess.apply(&[
        Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
            manifest: staged.manifest.clone(),
            source_sha256: staged.source_sha256.clone(),
            origin: [0.0, 0.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.40,
            emit_vis_blockers: false,
            emit_zones: false,
            bundle_path_hint: String::new(),
        })),
        Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
            manifest: staged.manifest.clone(),
            source_sha256: staged.source_sha256.clone(),
            origin: [512.0, 0.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.40,
            emit_vis_blockers: false,
            emit_zones: false,
            bundle_path_hint: String::new(),
        })),
    ])
    .unwrap();

    // Ensure both carry modelscale=1.40 (in case PlaceMprefab already writes it) and verify candidate discovery.
    let prop_ids: Vec<String> = sess
        .map()
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("prop_static"))
        .map(|e| e.id.clone())
        .collect();
    assert_eq!(prop_ids.len(), 2);
    for id in &prop_ids {
        sess.apply(&[Command::Set {
            target: id.clone(),
            properties: BTreeMap::from([("modelscale".to_owned(), "1.40".to_owned())]),
            remove: Vec::new(),
        }])
        .unwrap();
    }

    let cands = collect_scaled_prop_candidates(sess.map());
    assert_eq!(cands.len(), 2);
    assert!(
        cands.iter().all(|c| {
            c.origin_kind == ScaleBakeOriginKind::CustomMprefab && !c.is_already_baked
        })
    );

    assert_eq!(
        inspect_scale_bake_cache_status(
            &staged.model_path,
            1.40,
            ScaleBakeOriginKind::CustomMprefab,
            Some(&cache_root),
        ),
        ScaleCacheStatus::Unbaked
    );
    assert_eq!(
        inspect_scale_bake_cache_status(
            &staged.model_path,
            1.0,
            ScaleBakeOriginKind::CustomMprefab,
            Some(&cache_root),
        ),
        ScaleCacheStatus::Identity
    );

    let before_report = sess.run_checks_with_grid(64, 16);
    assert!(
        before_report
            .findings
            .iter()
            .any(|f| f.code == "scaled_static_prop_needs_rebake"),
        "expected guardian warning before True-Scale rebake"
    );

    // Deduplicated batch bake compiles BOTH instances in ONE StudioMDL invocation.
    let batches = bake_all_pending_scaled_props_offlock(
        sess.map(),
        &sess.asset_staging_root(),
        Some(&cache_root),
        game_dir.as_deref(),
    )
    .expect("bake_all_pending_scaled_props_offlock");
    assert_eq!(batches.len(), 1);
    let (grouped_ids, baked) = &batches[0];
    assert_eq!(grouped_ids.len(), 2);
    assert!(!baked.cache_hit);

    sess.apply(&[Command::ApplyScaledPropBake(Box::new(
        ApplyScaledPropBakeCmd {
            entity_ids: grouped_ids.clone(),
            source_model: baked.canonical_model_path.clone(),
            baked_model: baked.model_path.clone(),
            scale: baked.scale,
            cache_key: baked.cache_key.clone(),
            is_foliage: baked.is_foliage,
            has_phy: baked.has_phy,
        },
    ))])
    .unwrap();

    // Guardian warning clears cleanly after applying the baked variant.
    let after_report = sess.run_checks_with_grid(64, 16);
    assert!(
        !after_report
            .findings
            .iter()
            .any(|f| f.code == "scaled_static_prop_needs_rebake"),
        "guardian warning must clear after ApplyScaledPropBake"
    );

    // Second bake hits SHA-256 disk cache AND cache status reports Cached(_).
    assert!(matches!(
        inspect_scale_bake_cache_status(
            &staged.model_path,
            1.40,
            ScaleBakeOriginKind::CustomMprefab,
            Some(&cache_root),
        ),
        ScaleCacheStatus::Cached(_)
    ));
    let hit = bake_scaled_prop_offlock(
        &staged.model_path,
        1.40,
        ScaleBakeOriginKind::CustomMprefab,
        &sess.asset_staging_root(),
        Some(&cache_root),
        game_dir.as_deref(),
    )
    .expect("second bake cache hit");
    assert!(hit.cache_hit);
    assert_eq!(hit.cache_key, baked.cache_key);

    // Save As migrates models/mapire_scaled/*.mdl and original canonical model.
    sess.save_as(&proj_b).unwrap();
    let staging_b = proj_b.join(".omni_assets").join("game");
    assert!(staging_b.join(&baked.model_path).is_file());
    assert!(staging_b.join(&staged.model_path).is_file());

    // Verify describe() documents all 3 Paket 7.1b commands.
    for topic in [
        "bake_brushes_to_prop",
        "unbake_prop_to_brushes",
        "apply_scaled_prop_bake",
    ] {
        let desc = describe_topic(DescribeKind::Command, topic).unwrap();
        assert_eq!(desc.name, topic);
        assert!(!desc.fields.is_empty());
        assert!(desc.example.is_some());
    }
    let all = describe_topic(DescribeKind::Command, "all").unwrap();
    for topic in [
        "bake_brushes_to_prop",
        "unbake_prop_to_brushes",
        "apply_scaled_prop_bake",
    ] {
        assert!(all.topics.contains(&topic.to_owned()));
    }
}
