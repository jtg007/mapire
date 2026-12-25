//! Integration tests for Phase 7 Paket 7.1a `omni-session`:
//! custom `.mprefab` root staging & `AssetCatalog` resolution, stale Hot-Reload roundtrip,
//! PBR/`$ssbump` brush import live registration, blockout `.glb` export -> inspect -> compile,
//! and `.mapire` save/reopen auto-registration of `.omni_assets/game`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_session::{
    AssetStreamer, BlockSpec, BrushBumpMode, BrushImageInput, Command, DescribeKind,
    GlbCollisionMode, GlbCompileRequest, GlbScalePreset, HotReloadMprefabCmd, MPREFAB_SHA256_KEY,
    MaterialCategory, PbrBrushImportRequest, PlaceMprefabCmd, PositionSpec, Session,
    compile_glb_to_mprefab_offlock, custom_asset_fallback_root, describe_topic,
    detect_stale_placed_mprefabs, discover_studiomdl_summary, global_asset_catalog,
    import_pbr_brush_material_offlock, inspect_glb_offlock, load_mprefab_bundle,
    scan_mprefab_library_entries, stage_mprefab_bundle_offlock, write_mprefab_bundle,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static CATALOG_LOCK: Mutex<()> = Mutex::new(());

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("omni_71a_sess_{tag}_{}_{n}", std::process::id()));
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

fn solid_ppm_p6(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    for _ in 0..(w * h) {
        out.extend_from_slice(&rgb);
    }
    out
}

fn dist_bundle(name: &str) -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../mapire-asset-forge/dist")
        .join(name);
    p.is_file().then_some(p)
}

#[test]
fn real_mprefab_staging_resolves_mdl_phy_texture_and_reopen_autoregisters() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bundle_path) = dist_bundle("arch_bunker_demo.mprefab")
        .or_else(|| dist_bundle("be_fortress_portal_01.mprefab"))
    else {
        return;
    };
    let tmp = TempDir::new("stage_reopen");
    let proj_dir = tmp.path().join("test_proj.mapire");
    let mut sess = Session::new_in(&proj_dir).unwrap();
    let staging_root = sess.asset_staging_root();
    assert_eq!(staging_root, proj_dir.join(".omni_assets").join("game"));

    let staged = sess.stage_mprefab_bundle(&bundle_path).unwrap();
    assert!(staged.extracted_files > 0);
    let cat = global_asset_catalog();
    assert!(
        cat.inspect_model(&staged.model_path).is_some(),
        "MDL header should resolve"
    );
    if staged.phy_hull_count > 0 {
        assert!(
            cat.load_model_phy(&staged.model_path).is_some(),
            "PHY hulls should resolve"
        );
    }
    if let Some(first_vmt) = staged.manifest.materials.first() {
        let norm_mat = first_vmt
            .trim_start_matches("materials/")
            .trim_end_matches(".vmt");
        assert!(
            cat.load_texture_rgba(norm_mat).is_some(),
            "VTF texture should resolve"
        );
    }

    // Place selects the `prop_static` entity automatically.
    let applied = sess
        .apply(&[Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
            manifest: staged.manifest.clone(),
            source_sha256: staged.source_sha256.clone(),
            origin: [0.0, 0.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
            emit_vis_blockers: true,
            emit_zones: true,
            bundle_path_hint: staged.bundle_path.to_string_lossy().into_owned(),
        }))])
        .unwrap();
    assert_eq!(applied.selection, vec!["mp_001".to_owned()]);
    sess.save().unwrap();
    drop(sess);

    // Reopening the `.mapire` auto-registers `.omni_assets/game` and resolves the MDL header.
    let reopened = Session::open(&proj_dir).unwrap();
    assert!(reopened.asset_staging_root().is_dir());
    assert!(
        global_asset_catalog()
            .inspect_model(&staged.model_path)
            .is_some()
    );
}

#[test]
fn stale_detection_hot_reload_roundtrip_and_describe_docs() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bundle_path) = dist_bundle("arch_bunker_demo.mprefab") else {
        return;
    };
    let tmp = TempDir::new("stale_reload");
    let staging = tmp.path().join("game");
    let staged = stage_mprefab_bundle_offlock(&bundle_path, &staging).unwrap();

    let mut sess = Session::new_in_memory();
    sess.apply(&[Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
        manifest: staged.manifest.clone(),
        source_sha256: "outdated_sha_000".to_owned(),
        origin: [128.0, 128.0, 0.0],
        yaw_deg: 45.0,
        scale: 1.0,
        emit_vis_blockers: true,
        emit_zones: true,
        bundle_path_hint: staged.bundle_path.to_string_lossy().into_owned(),
    }))])
    .unwrap();

    let lib = scan_mprefab_library_entries(&[bundle_path.parent().unwrap().to_path_buf()]);
    let stale = detect_stale_placed_mprefabs(sess.map(), &lib);
    assert_eq!(stale.len(), 1);
    assert_eq!(stale[0].asset_id, staged.asset_id);
    assert_eq!(stale[0].disk_sha256, staged.source_sha256);

    sess.apply(&[Command::HotReloadMprefab(Box::new(HotReloadMprefabCmd {
        manifest: staged.manifest.clone(),
        new_source_sha256: stale[0].disk_sha256.clone(),
        bundle_path_hint: stale[0].bundle_path.to_string_lossy().into_owned(),
        sync_vis_and_zones: true,
    }))])
    .unwrap();
    assert!(detect_stale_placed_mprefabs(sess.map(), &lib).is_empty());
    let ent = sess
        .map()
        .entities
        .iter()
        .find(|e| e.id == "mp_001")
        .unwrap();
    assert_eq!(
        ent.properties.get(MPREFAB_SHA256_KEY).map(String::as_str),
        Some(staged.source_sha256.as_str())
    );

    // MCP `describe` documents all 3 new commands concisely.
    let all = describe_topic(DescribeKind::Command, "all").unwrap();
    for name in [
        "place_mprefab",
        "replace_blockout_with_mprefab",
        "hot_reload_mprefab",
    ] {
        assert!(all.topics.iter().any(|t| t == name), "missing topic {name}");
        let doc = describe_topic(DescribeKind::Command, name).unwrap();
        assert!(!doc.summary.is_empty() && doc.example.is_some());
    }
}

#[test]
fn pbr_ssbump_brush_import_registers_live_in_material_picker() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("pbr_import");
    let asset_root = tmp.path().join("game");
    let slug = format!("unit71a_cobble_{}", std::process::id());
    let mut req = PbrBrushImportRequest::new(
        &slug,
        BrushImageInput {
            bytes: solid_ppm_p6(32, 32, [132, 128, 120]),
            ext_hint: "ppm".to_owned(),
        },
    );
    req.bump_mode = BrushBumpMode::ValveSsbump;
    req.max_dim = 32;
    let res = import_pbr_brush_material_offlock(&req, &asset_root).unwrap();
    assert!(res.vmt_text.contains("\"$ssbump\" \"1\""));

    let mat_key = format!("omni_pbr/{slug}");
    let cat = global_asset_catalog();
    assert!(cat.is_custom_brush_material(&mat_key));
    let hits = cat.search_brush_materials(&slug, MaterialCategory::All, 16);
    assert_eq!(hits.first().map(String::as_str), Some(mat_key.as_str()));
    assert!(cat.load_texture_rgba(&mat_key).is_some());
}

#[test]
fn blockout_glb_export_inspect_and_optional_studiomdl_compile() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TempDir::new("glb_roundtrip");
    let mut sess = Session::new_in_memory();
    let created = sess
        .apply(&[Command::Block {
            name: Some("test_crate".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [128.0, 96.0, 64.0],
                material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            },
        }])
        .unwrap();
    let glb_path = tmp.path().join("crate_blk.glb");
    let exported = sess
        .export_blockout_glb(
            &created.created_ids,
            &glb_path,
            GlbScalePreset::Metric,
            true,
        )
        .unwrap();
    assert!(exported.output_path.is_file());
    assert!(exported.sidecar_path.as_ref().is_some_and(|p| p.is_file()));
    assert_eq!(exported.collision_hull_count, 1);

    let report = inspect_glb_offlock(
        &exported.output_path,
        GlbScalePreset::Metric,
        GlbCollisionMode::Auto,
        Some("omni71a_box"),
    )
    .unwrap();
    assert!(report.collision_ok());
    assert_eq!(report.explicit_hull_names.len(), 1);

    if discover_studiomdl_summary(None).is_some() {
        let out_bundle = tmp.path().join("omni71a_box.mprefab");
        let staging = tmp.path().join("game");
        let mut req = GlbCompileRequest::new(exported.output_path, out_bundle);
        req.asset_id = Some("omni71a_box".to_owned());
        req.scale_preset = GlbScalePreset::Metric;
        let compiled = compile_glb_to_mprefab_offlock(&req, &staging).unwrap();
        assert_eq!(compiled.solid_count, 1);
        assert!(
            global_asset_catalog()
                .inspect_model(&compiled.staged.model_path)
                .is_some()
        );
        assert!(
            global_asset_catalog()
                .load_model_phy(&compiled.staged.model_path)
                .is_some()
        );
    }
}

#[test]
fn asset_streamer_drops_stale_events_after_clear_cache_tracking() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut streamer = AssetStreamer::new();
    let g0 = streamer.generation();
    assert!(streamer.request_texture("omni_synth/nonexistent_71a_a"));
    assert!(streamer.request_texture("omni_synth/nonexistent_71a_b"));
    assert_eq!(streamer.pending_count(), 2);

    streamer.clear_cache_tracking();
    assert_eq!(streamer.generation(), g0 + 1);
    assert_eq!(streamer.pending_count(), 0);
    std::thread::sleep(std::time::Duration::from_millis(80));
    assert!(streamer.drain_ready(16).is_empty());
}

#[test]
fn stale_detection_catches_manifest_change_with_identical_source_sha256() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(base_bundle_path) = dist_bundle("arch_bunker_demo.mprefab") else {
        return;
    };
    let loaded = load_mprefab_bundle(&base_bundle_path).unwrap();
    let tmp = TempDir::new("same_sha_stale");
    let lib_dir = tmp.path().join("lib");
    let bundle_path = lib_dir.join("arch_bunker_demo.mprefab");

    let mut m1 = loaded.manifest.clone();
    m1.source_sha256 = Some("same_glb_sha256".to_owned());
    let files: BTreeMap<String, Vec<u8>> = loaded.game_files.clone();
    write_mprefab_bundle(&bundle_path, &m1, None, &files, None).unwrap();
    let staged1 = stage_mprefab_bundle_offlock(&bundle_path, &tmp.path().join("game")).unwrap();

    let mut sess = Session::new_in_memory();
    sess.apply(&[Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
        manifest: staged1.manifest.clone(),
        source_sha256: staged1.source_sha256.clone(),
        origin: [0.0, 0.0, 0.0],
        yaw_deg: 0.0,
        scale: 1.0,
        emit_vis_blockers: true,
        emit_zones: true,
        bundle_path_hint: bundle_path.to_string_lossy().into_owned(),
    }))])
    .unwrap();
    let lib = scan_mprefab_library_entries(std::slice::from_ref(&lib_dir));
    assert!(detect_stale_placed_mprefabs(sess.map(), &lib).is_empty());

    // Re-write bundle with IDENTICAL `source_sha256` but changed `surfaceprop`.
    let mut m2 = m1;
    m2.surfaceprop = "metal".to_owned();
    write_mprefab_bundle(&bundle_path, &m2, None, &files, None).unwrap();
    let lib2 = scan_mprefab_library_entries(&[lib_dir]);
    let stale = detect_stale_placed_mprefabs(sess.map(), &lib2);
    assert_eq!(stale.len(), 1);
    assert_ne!(stale[0].disk_sha256, staged1.source_sha256);
    assert!(stale[0].disk_sha256.starts_with("b3:"));
}

#[test]
fn save_as_migrates_temp_assets_and_isolates_projects_a_and_b() {
    let _cat_guard = CATALOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bundle_path) = dist_bundle("arch_bunker_demo.mprefab") else {
        return;
    };
    let tmp = TempDir::new("migrate_iso");
    let proj_a = tmp.path().join("proj_a.mapire");
    let proj_b = tmp.path().join("proj_b.mapire");
    let fb_root = custom_asset_fallback_root();

    let slug_a = format!("iso71a_a_{}", std::process::id());
    let mut req_a = PbrBrushImportRequest::new(
        &slug_a,
        BrushImageInput {
            bytes: solid_ppm_p6(16, 16, [120, 140, 160]),
            ext_hint: "ppm".to_owned(),
        },
    );
    req_a.max_dim = 16;
    let pbr_res = import_pbr_brush_material_offlock(&req_a, &fb_root).unwrap();
    let staged = stage_mprefab_bundle_offlock(&bundle_path, &fb_root).unwrap();

    let mat_a = format!("omni_pbr/{slug_a}");
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Block {
            name: Some("pbr_blk".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [64.0, 64.0, 64.0],
                material: Some(mat_a.clone()),
            },
        },
        Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
            manifest: staged.manifest.clone(),
            source_sha256: staged.source_sha256.clone(),
            origin: [128.0, 0.0, 0.0],
            yaw_deg: 0.0,
            scale: 1.0,
            emit_vis_blockers: false,
            emit_zones: false,
            bundle_path_hint: staged.bundle_path.to_string_lossy().into_owned(),
        })),
    ])
    .unwrap();

    sess.save_as(&proj_a).unwrap();
    for p in &pbr_res.written_paths {
        let _ = fs::remove_file(p);
    }
    let a_assets = proj_a.join(".omni_assets").join("game");
    assert!(a_assets.join(format!("materials/{mat_a}.vmt")).is_file());
    assert!(a_assets.join(&staged.model_path).is_file());
    assert!(global_asset_catalog().is_custom_brush_material(&mat_a));
    assert!(
        global_asset_catalog()
            .inspect_model(&staged.model_path)
            .is_some()
    );
    drop(sess);

    // Opening Project B (no custom assets) MUST NOT see Project A's custom brush material or model.
    let _sess_b = Session::new_in(&proj_b).unwrap();
    assert!(!global_asset_catalog().is_custom_brush_material(&mat_a));
    assert!(
        global_asset_catalog()
            .inspect_model(&staged.model_path)
            .is_none()
    );

    // Reopening Project A restores them cleanly.
    let _sess_a2 = Session::open(&proj_a).unwrap();
    assert!(global_asset_catalog().is_custom_brush_material(&mat_a));
    assert!(
        global_asset_catalog()
            .inspect_model(&staged.model_path)
            .is_some()
    );
}
