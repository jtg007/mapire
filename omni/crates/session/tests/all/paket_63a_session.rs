use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_session::{
    AtmospherePreset, BlockSpec, Command, MapReleaseConfig, MinimapAnnotation,
    MinimapAnnotationColor, MinimapCoordMode, MinimapStrokeKind, MinimapTheme,
    MinimapZoneOverlayKind, PositionSpec, ReleaseStage, Session, SessionError,
    sector_code_at_world, sector_grid_dims,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("omni_63a_{label}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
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

fn custom_release_config() -> MapReleaseConfig {
    let mut cfg = MapReleaseConfig {
        map_name: "  Emp-Canyon_A1 ".to_owned(),
        ef_baseswap: true,
        refinery_multiplier: 1.5,
        res_mult_be: 1.25,
        res_mult_nf: 1.1,
        reinf_mult_be: 0.9,
        reinf_mult_nf: 1.2,
        vote_commander_time: 45,
        vote_commander_limit: 0.4,
        research_multiplier: 0.75,
        custom_cvars: "mp_timelimit 60".to_owned(),
        ..MapReleaseConfig::default()
    };
    cfg.briefing.nf_description = "NF controls the northern canyon pass.".to_owned();
    cfg.briefing.nf_objective = "Hold middle refineries and breach the south gate.".to_owned();
    cfg.briefing.imp_description = "BE holds the southern plateau fortress.".to_owned();
    cfg.briefing.imp_objective = "Flank east and destroy the NF CV.".to_owned();
    cfg.briefing.tunnel_layer = true;
    cfg.briefing.draw_sector_grid = true;
    cfg.briefing.sector_override_px = None;
    cfg
}

#[test]
fn release_config_persists_byte_identically_and_loads_legacy_map_toml() {
    let tmp = TempDir::new("meta");
    let proj_dir = tmp.path().join("emp_canyon.mapire");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    let undo_before = session.history().undo_len();
    session.set_release_config(custom_release_config());
    assert_eq!(session.history().undo_len(), undo_before);
    assert_eq!(session.release_config().map_name, "emp_canyon_a1");
    assert!(session.dirty());

    session.save().expect("save #1");
    let toml_1 = fs::read(proj_dir.join("map.toml")).expect("read map.toml #1");
    assert!(!toml_1.contains(&b'\r'));
    drop(session);

    let mut reopened = Session::open(&proj_dir).expect("reopen");
    let got = reopened.release_config();
    assert_eq!(got.map_name, "emp_canyon_a1");
    assert!(got.ef_baseswap);
    assert_eq!(got.vote_commander_time, 45);
    assert_eq!(got.research_multiplier, 0.75);
    assert_eq!(
        got.briefing.nf_description,
        "NF controls the northern canyon pass."
    );
    assert_eq!(
        got.briefing.imp_objective,
        "Flank east and destroy the NF CV."
    );
    assert!(got.briefing.tunnel_layer);
    assert_eq!(got.briefing.sector_override_px, None);

    reopened.save().expect("save #2");
    let toml_2 = fs::read(proj_dir.join("map.toml")).expect("read map.toml #2");
    assert_eq!(
        toml_1, toml_2,
        "map.toml with [release] must stay byte-identical"
    );
    drop(reopened);

    let raw = String::from_utf8(toml_2).expect("utf8");
    let legacy = raw
        .split("[release]")
        .next()
        .expect("prefix before [release]");
    fs::write(proj_dir.join("map.toml"), legacy.as_bytes()).expect("write legacy map.toml");

    let legacy_session = Session::open(&proj_dir).expect("open legacy project");
    assert_eq!(
        legacy_session.release_config(),
        &MapReleaseConfig::default()
    );
    assert_eq!(
        legacy_session.resolved_release_config().map_name,
        "emp_canyon"
    );
}

#[test]
fn sync_overview_camera_sets_pose_supports_undo_and_rejects_skybox() {
    let mut session = Session::new_in_memory();
    session
        .apply(&[
            Command::Block {
                name: Some("arena_floor".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(-2048.0, -2048.0, -64.0),
                    size: [4096.0, 4096.0, 64.0],
                    material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
                },
            },
            Command::Object {
                name: Some("ov_old".to_owned()),
                classname: "emp_info_map_overview".to_owned(),
                origin: Some(PositionSpec::absolute(0.0, 0.0, 500.0)),
                properties: BTreeMap::from([
                    ("angles".to_owned(), "90 0 0".to_owned()),
                    ("scale".to_owned(), "12".to_owned()),
                ]),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("seed arena");

    session
        .apply_atmosphere_preset(AtmospherePreset::AlpineNoon, true, false)
        .expect("add detached 3d skybox + sky_camera");

    let (_, excluded) = session.compute_playable_overview();
    assert!(excluded > 0, "expected detached 3D skybox blocks excluded");

    let err = session
        .sync_overview_camera_from_3d([0.0, 0.0, 4096.0], 45.0, 90.0)
        .expect_err("skybox camera must be rejected");
    assert!(matches!(err, SessionError::InvalidConfig(_)));
    assert!(err.to_string().contains("skybox"));

    let undo_before = session.history().undo_len();
    let ent_id = session
        .sync_overview_camera_from_3d([128.4, -256.2, 1024.1], 72.54, 224.74)
        .expect("sync valid overview camera");
    assert_eq!(session.history().undo_len(), undo_before + 1);

    let ov = session
        .map()
        .entities
        .iter()
        .find(|e| e.id == ent_id)
        .expect("ov");
    assert_eq!(
        ov.properties.get("origin").map(String::as_str),
        Some("128 -256 1024")
    );
    assert_eq!(
        ov.properties.get("angles").map(String::as_str),
        Some("72.5 -135.3 0")
    );
    assert!(!ov.properties.contains_key("scale"));

    // Boundary check: pitch clamped to [-89.0, 90.0] and yaw wrapped into (-180.0, 180.0].
    session
        .sync_overview_camera_from_3d([128.0, -256.0, 1024.0], -95.0, -180.0)
        .expect("clamped pitch + wrapped yaw");
    let clamped = session
        .map()
        .entities
        .iter()
        .find(|e| e.id == ent_id)
        .expect("ov");
    assert_eq!(
        clamped.properties.get("angles").map(String::as_str),
        Some("-89.0 180.0 0")
    );
    session.undo().expect("undo clamp");

    session.undo().expect("undo");
    let reverted = session
        .map()
        .entities
        .iter()
        .find(|e| e.id == ent_id)
        .expect("ov");
    assert_eq!(
        reverted.properties.get("origin").map(String::as_str),
        Some("0 0 500")
    );
    assert_eq!(
        reverted.properties.get("scale").map(String::as_str),
        Some("12")
    );

    session.redo().expect("redo");
    let redone = session
        .map()
        .entities
        .iter()
        .find(|e| e.id == ent_id)
        .expect("ov");
    assert_eq!(
        redone.properties.get("origin").map(String::as_str),
        Some("128 -256 1024")
    );
    assert!(!redone.properties.contains_key("scale"));
}

#[test]
fn atomic_release_bump_synchronizes_metadata_worldspawn_and_overview() {
    let mut session = Session::new_in_memory();
    session
        .apply(&[Command::Block {
            name: Some("floor".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(-1024.0, -1024.0, -64.0),
                size: [2048.0, 2048.0, 64.0],
                material: Some("DEV/DEV_MEASUREWALL01A".to_owned()),
            },
        }])
        .expect("seed floor");

    let cfg = MapReleaseConfig {
        map_name: "emp_ridge_a1".to_owned(),
        ..MapReleaseConfig::default()
    };
    session.set_release_config(cfg);

    let (old_1, new_1) = session.atomic_release_bump(None).expect("a1 -> a2");
    assert_eq!(
        (old_1.as_str(), new_1.as_str()),
        ("emp_ridge_a1", "emp_ridge_a2")
    );
    assert_eq!(session.release_config().map_name, "emp_ridge_a2");
    assert_eq!(
        session
            .map()
            .world_properties
            .get("comment")
            .map(String::as_str),
        Some("emp_ridge_a2")
    );
    assert!(
        session
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "emp_info_map_overview" && !e.properties.contains_key("scale"))
    );

    session
        .sync_overview_camera_from_3d([320.0, -160.0, 950.0], 60.0, 45.0)
        .expect("custom pose");

    let (old_2, new_2) = session
        .atomic_release_bump(Some(ReleaseStage::Rc))
        .expect("a2 -> rc1");
    assert_eq!(
        (old_2.as_str(), new_2.as_str()),
        ("emp_ridge_a2", "emp_ridge_rc1")
    );
    assert_eq!(session.release_config().map_name, "emp_ridge_rc1");
    assert_eq!(
        session
            .map()
            .world_properties
            .get("comment")
            .map(String::as_str),
        Some("emp_ridge_rc1")
    );
    let ov = session
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "emp_info_map_overview")
        .expect("overview entity");
    assert_eq!(
        ov.properties.get("origin").map(String::as_str),
        Some("320 -160 950")
    );
    assert_eq!(
        ov.properties.get("angles").map(String::as_str),
        Some("60.0 45.0 0")
    );

    // Regression (audit #340 Important #3): Undo/Redo syncs metadata.release.map_name with worldspawn.comment.
    session.undo().expect("undo a2 -> rc1 back to a2");
    assert_eq!(
        session
            .map()
            .world_properties
            .get("comment")
            .map(String::as_str),
        Some("emp_ridge_a2")
    );
    assert_eq!(session.resolved_release_config().map_name, "emp_ridge_a2");

    session.redo().expect("redo back to rc1");
    assert_eq!(
        session
            .map()
            .world_properties
            .get("comment")
            .map(String::as_str),
        Some("emp_ridge_rc1")
    );
    assert_eq!(session.resolved_release_config().map_name, "emp_ridge_rc1");

    // Undo removing worldspawn.comment clears release.map_name back to fallback.
    session.undo().expect("undo rc1 -> a2");
    session.undo().expect("undo custom pose");
    session.undo().expect("undo a1 -> a2 back to no comment");
    assert!(!session.map().world_properties.contains_key("comment"));
    assert!(session.release_config().map_name.is_empty());
}

#[test]
fn export_release_bundle_writes_all_synchronized_files_and_fastdl_bz2() {
    let tmp = TempDir::new("bundle");
    let fake_bsp = tmp.path().join("compiled_input.bsp");
    fs::write(
        &fake_bsp,
        b"VBSP\x14\x00\x00\x00TEST_BSP_PAYLOAD_0123456789",
    )
    .expect("write dummy bsp");

    let mut session = Session::new_empires_starter().expect("starter");
    session.set_release_config(custom_release_config());
    let (snap_map, snap_cfg) = session.prepare_release_bundle_snapshot();
    assert_eq!(snap_cfg.map_name, "emp_canyon_a1");
    assert_eq!(snap_map.blocks.len(), session.map().blocks.len());

    let out_root = tmp.path().join("dist");
    let result = session
        .export_release_bundle(&out_root, Some(&fake_bsp), true)
        .expect("export release bundle");
    assert_eq!(result.map_name, "emp_canyon_a1");

    for path in [
        &result.maps_vtf,
        &result.maps_vmt,
        &result.vgui_vtf,
        &result.vgui_vmt,
        &result.resource_txt,
        &result.map_cfg,
        &result.map_res,
    ] {
        assert!(path.is_file(), "missing bundle file {}", path.display());
    }

    assert!(result.bsp_path.as_ref().expect("bsp_path").is_file());
    let bz2_bytes = fs::read(result.fastdl_bz2_path.as_ref().expect("bz2_path")).expect("read bz2");
    assert!(bz2_bytes.len() > 3 && bz2_bytes.starts_with(b"BZh"));
    assert_eq!(result.fastdl_bz2_bytes, Some(bz2_bytes.len() as u64));

    let res_txt = fs::read_to_string(&result.resource_txt).expect("read resource txt");
    assert!(res_txt.contains("NF controls the northern canyon pass."));
    assert!(res_txt.contains("Flank east and destroy the NF CV."));

    let cfg_txt = fs::read_to_string(&result.map_cfg).expect("read map cfg");
    assert!(cfg_txt.contains("ef_baseswap 1"));
    assert!(cfg_txt.contains("emp_sv_vote_commander_time 45"));
    assert!(cfg_txt.contains("emp_sv_research_multiplier 0.75"));
    assert!(cfg_txt.contains("mp_timelimit 60"));

    let res_manifest = fs::read_to_string(&result.map_res).expect("read res manifest");
    assert!(res_manifest.contains("materials/maps/emp_canyon_a1.vtf"));
    assert!(res_manifest.contains("materials/vgui/maps/emp_canyon_a1.vmt"));
    assert!(res_manifest.contains("resource/maps/emp_canyon_a1.txt"));
}

#[test]
fn minimap_editor_persists_normalizes_and_renders_into_bundle_vtf() {
    use MinimapAnnotation as A;
    let tmp = TempDir::new("minimap_editor");
    let proj_dir = tmp.path().join("emp_editor.mapire");
    let mut cfg = MapReleaseConfig {
        map_name: "emp_editor_a1".to_owned(),
        ..Default::default()
    };
    let e = &mut cfg.briefing.editor;
    (e.coord_mode, e.theme) = (MinimapCoordMode::PerimeterOnly, MinimapTheme::TacticalDark);
    (e.show_contours, e.show_markers, e.show_compass) = (false, false, false);
    (e.grid_opacity, e.brightness, e.contrast) = (0.42, 1.18, 1.22);
    e.bounds_padding_pct = 12.5;
    (e.bounds_offset_x_hu, e.bounds_offset_y_hu) = (-0.0, 256.0);
    let road = A::Polyline {
        kind: MinimapStrokeKind::MainRoad,
        width_hu: 4096.0,
        points_xy: vec![[-1024.0, -0.0], [1024.0, 512.0]],
    };
    let zone = A::ZoneRect {
        kind: MinimapZoneOverlayKind::Danger,
        min_xy: [512.0, 768.0],
        max_xy: [-256.0, -0.0],
    };
    let label = A::Label {
        pos_xy: [-0.0, 384.0],
        text: "MID".to_owned(),
        color: MinimapAnnotationColor::Gold,
        scale: 9.0,
    };
    e.annotations = vec![road, zone, label];

    let vtf = |s: &Session, sub: &str| {
        let p = s.export_release_bundle(&tmp.path().join(sub), None, false);
        fs::read(p.expect("bundle").maps_vtf).expect("vtf")
    };
    let mut s = Session::new_in(&proj_dir).expect("create");
    let base_vtf = vtf(&s, "base");
    assert_eq!(base_vtf.len(), 3_145_808);
    s.set_release_config(cfg);
    let ed = &s.release_config().briefing.editor;
    assert!(ed.bounds_offset_x_hu == 0.0 && ed.bounds_offset_x_hu.is_sign_positive());
    assert!(matches!(&ed.annotations[..], [
        A::Polyline { width_hu, points_xy, .. }, A::ZoneRect { min_xy, max_xy, .. }, A::Label { pos_xy, scale, .. }
    ] if *width_hu == 2048.0 && points_xy[0][1] == 0.0 && points_xy[0][1].is_sign_positive()
        && (*min_xy, *max_xy) == ([-256.0, 0.0], [512.0, 768.0]) && min_xy[1].is_sign_positive()
        && pos_xy[0] == 0.0 && pos_xy[0].is_sign_positive() && *scale == 2.5));
    let expected = s.release_config().clone();
    s.save().expect("save #1");
    let toml_1 = fs::read(proj_dir.join("map.toml")).expect("toml #1");
    drop(s);
    let mut re = Session::open(&proj_dir).expect("reopen");
    assert_eq!(re.release_config(), &expected);
    re.save().expect("save #2");
    assert_eq!(toml_1, fs::read(proj_dir.join("map.toml")).unwrap());
    let (ov, _) = re.compute_playable_overview();
    assert!(sector_grid_dims(&ov).0 >= 1 && sector_grid_dims(&ov).1 >= 1);
    assert_eq!(
        sector_code_at_world(&ov, ov.min_bounds_x, ov.max_bounds_y),
        "A1"
    );
    let ed_vtf = vtf(&re, "ed");
    assert!(ed_vtf.len() == 3_145_808 && base_vtf != ed_vtf);
    let mut bad = MapReleaseConfig::default();
    let be = &mut bad.briefing.editor;
    (be.grid_opacity, be.brightness, be.contrast) = (f32::NAN, f32::INFINITY, -5.0);
    (be.bounds_padding_pct, be.bounds_offset_x_hu) = (99.0, f64::NAN);
    let b_pts = vec![[f64::NAN, f64::INFINITY]];
    be.annotations = vec![
        A::Polyline {
            kind: MinimapStrokeKind::FlankRoute,
            width_hu: 4.0,
            points_xy: b_pts,
        },
        A::Label {
            pos_xy: [f64::NEG_INFINITY, 0.0],
            text: "X".into(),
            color: MinimapAnnotationColor::Cyan,
            scale: f32::NAN,
        },
    ];
    re.set_release_config(bad);
    let fx = &re.release_config().briefing.editor;
    assert_eq!(
        (fx.grid_opacity, fx.brightness, fx.contrast),
        (0.78, 1.0, 0.7)
    );
    assert_eq!((fx.bounds_padding_pct, fx.bounds_offset_x_hu), (35.0, 0.0));
    assert!(matches!(&fx.annotations[..], [
        A::Polyline { width_hu, points_xy, .. }, A::Label { pos_xy, scale, .. }
    ] if *width_hu == 32.0 && points_xy[0] == [0.0, 0.0] && pos_xy[0] == 0.0 && *scale == 1.0));
}
