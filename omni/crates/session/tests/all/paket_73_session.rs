//! Phase 7, Paket 7.3 session acceptance tests: bookmarks sync, BSP-Rescue, real `vbsp++`
//! decompile -> `Session::import_vmf`, `.nav` verification, `Session::describe`, and deploy guard.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use glam::DVec3;
use omni_session::{
    Block, BlockSpec, BotSmokeRequest, BspDecompileOptions, BspRescueCmd, BspRescueOptions,
    CameraBookmark, Command, DedicatedServerInstall, DescribeKind, DisplacementGrid, Entity,
    IsolatedDeployRequest, Map, NativeCompileProfile, PositionSpec, RebaseMapCmd, RebaseTargetMode,
    Session, analyze_bsp_rescue_offlock, canonical_map_hash, decompile_bsp_offlock,
    deploy_isolated_server_offlock, discover_dedicated_server_summary, prepare_bsp_rescue_offlock,
    preview_smart_rebase, run_isolated_bot_smoke_offlock_cancellable, verify_nav_file_offlock,
};
use omni_source::{
    PlayCompileOptions, compile_for_play, discover_compiler_toolchain, discover_empires_game_dir,
    write_vmf,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("omni_s73_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn blk(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).expect("box")
}

fn push_nav_area(buf: &mut Vec<u8>, id: u32, nw: [f32; 3], se: [f32; 3], dirs: [&[u32]; 4]) {
    buf.extend_from_slice(&id.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    for c in nw.into_iter().chain(se) {
        buf.extend_from_slice(&c.to_le_bytes());
    }
    buf.extend_from_slice(&nw[2].to_le_bytes());
    buf.extend_from_slice(&se[2].to_le_bytes());
    for links in dirs {
        buf.extend_from_slice(&(links.len() as u32).to_le_bytes());
        for &t in links {
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }
    buf.push(0);
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&[0u8; 8 + 8 + 16 + 4 + 4]);
}

fn build_disp_room() -> Map {
    let mut map = Map::new();
    let (wall, sky, floor) = (
        "DEV/DEV_MEASUREWALL01A",
        "TOOLS/TOOLSSKYBOX",
        "DEV/DEV_MEASUREGENERIC01B",
    );
    for (id, lo, hi, mat) in [
        ("bot", [-32.0, -32.0, -96.0], [544.0, 544.0, -64.0], wall),
        ("top", [-32.0, -32.0, 256.0], [544.0, 544.0, 288.0], sky),
        ("w", [-32.0, -32.0, -64.0], [0.0, 544.0, 256.0], wall),
        ("e", [512.0, -32.0, -64.0], [544.0, 544.0, 256.0], wall),
        ("s", [0.0, -32.0, -64.0], [512.0, 0.0, 256.0], wall),
        ("n", [0.0, 512.0, -64.0], [512.0, 544.0, 256.0], wall),
    ] {
        map.blocks.push(blk(id, lo, hi, mat));
    }
    let mut disp_blk = blk("disp_floor", [0.0, 0.0, -32.0], [512.0, 512.0, 0.0], floor);
    let mut grid = DisplacementGrid::flat(3, [0.0, 0.0, 0.0]).expect("power 3");
    let side = grid.side();
    for r in 0..side {
        for c in 0..side {
            let d2 = (r as f64 - 2.0).powi(2) + (c as f64 - 6.0).powi(2);
            let i = grid.idx(r, c);
            grid.normals[i] = [0.0, 0.0, 1.0];
            grid.distances[i] = 40.0 * (-d2 / 2.5).exp();
        }
    }
    disp_blk
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .displacement = Some(Arc::new(grid));
    map.blocks.push(disp_blk);
    map.entities.push(
        Entity::point("fog", "env_fog_controller")
            .with_property("origin", "64 64 64")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("farz", "49152")
            .with_property("fogstart", "2048")
            .with_property("fogend", "16384")
            .with_property("fogcolor", "180 200 220"),
    );
    map.entities.push(
        Entity::point("sun", "light_environment")
            .with_property("origin", "64 64 128")
            .with_property("angles", "-45 30 0")
            .with_property("_light", "255 245 220 200"),
    );
    map.entities.push(
        Entity::point("sp", "emp_info_player_imp")
            .with_property("origin", "128 128 16")
            .with_property("angles", "0 0 0"),
    );
    map
}

#[test]
fn rebase_syncs_and_persists_camera_bookmarks_across_undo_redo() {
    let tmp = TempDir::new("bookmarks");
    let proj = tmp.0.join("proj.mapire");
    let mut session = Session::new_empires_starter_in(&proj).expect("starter project");
    let orig_hash = canonical_map_hash(session.map());
    session.add_camera_bookmark(CameraBookmark {
        name: "North".into(),
        position: [100.0, 200.0, 300.0],
        yaw_deg: 90.0,
        pitch_deg: -15.0,
    });
    session.add_camera_bookmark(CameraBookmark {
        name: "South".into(),
        position: [-50.0, 128.0, 64.0],
        yaw_deg: -90.0,
        pitch_deg: -10.0,
    });

    let delta = [1024.0, -512.0, 256.0];
    let preview = preview_smart_rebase(session.map(), RebaseTargetMode::Delta(delta)).unwrap();
    assert_eq!(canonical_map_hash(session.map()), orig_hash);
    assert_eq!(preview.delta_hu, delta);
    assert!(preview.blocks_shifted > 0);

    session
        .apply(&[Command::RebaseMap(Box::new(RebaseMapCmd {
            delta_hu: delta,
        }))])
        .unwrap();
    assert_eq!(session.take_pending_viewport_rebase_delta(), Some(delta));
    assert_eq!(session.take_pending_viewport_rebase_delta(), None);
    let center_preview = preview_smart_rebase(
        session.map(),
        RebaseTargetMode::CenterToOrigin {
            snap_grid_hu: 16.0,
            keep_z: true,
        },
    )
    .unwrap();
    assert!(center_preview.blocks_shifted > 0 && center_preview.delta_hu[2] == 0.0);
    let rebased_hash = canonical_map_hash(session.map());
    assert_ne!(rebased_hash, orig_hash);
    assert_eq!(
        session.camera_bookmarks()[0].position,
        [1124.0, -312.0, 556.0]
    );
    assert_eq!(
        session.camera_bookmarks()[1].position,
        [974.0, -384.0, 320.0]
    );

    let bm_path = proj.join(".local").join("bookmarks.json");
    let disk: Vec<CameraBookmark> = serde_json::from_slice(&fs::read(&bm_path).unwrap()).unwrap();
    assert_eq!(disk[0].position, [1124.0, -312.0, 556.0]);

    session.undo().unwrap();
    assert_eq!(
        session.take_pending_viewport_rebase_delta(),
        Some([-delta[0], -delta[1], -delta[2]])
    );
    assert_eq!(session.take_pending_viewport_rebase_delta(), None);
    assert_eq!(canonical_map_hash(session.map()), orig_hash);
    assert_eq!(
        session.camera_bookmarks()[0].position,
        [100.0, 200.0, 300.0]
    );
    let disk_undo: Vec<CameraBookmark> =
        serde_json::from_slice(&fs::read(&bm_path).unwrap()).unwrap();
    assert_eq!(disk_undo[0].position, [100.0, 200.0, 300.0]);

    session.redo().unwrap();
    assert_eq!(session.take_pending_viewport_rebase_delta(), Some(delta));
    assert_eq!(session.take_pending_viewport_rebase_delta(), None);
    assert_eq!(canonical_map_hash(session.map()), rebased_hash);
    assert_eq!(
        session.camera_bookmarks()[0].position,
        [1124.0, -312.0, 556.0]
    );

    session
        .apply(&[Command::Block {
            name: Some("extra".into()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [64.0, 64.0, 64.0],
                material: None,
            },
        }])
        .unwrap();
    assert_eq!(session.take_pending_viewport_rebase_delta(), None);
    session.apply(&[Command::Undo { steps: 2 }]).unwrap();
    assert_eq!(
        session.take_pending_viewport_rebase_delta(),
        Some([-delta[0], -delta[1], -delta[2]])
    );
    assert_eq!(
        session.camera_bookmarks()[0].position,
        [100.0, 200.0, 300.0]
    );
    session.apply(&[Command::Redo { steps: 2 }]).unwrap();
    assert_eq!(session.take_pending_viewport_rebase_delta(), Some(delta));
    assert_eq!(session.take_pending_viewport_rebase_delta(), None);
    assert_eq!(
        session.camera_bookmarks()[0].position,
        [1124.0, -312.0, 556.0]
    );
}

#[test]
fn bsp_rescue_offlock_and_command_roundtrip_to_zero_findings() {
    let mut map = Map::new();
    map.blocks.push(blk(
        "floor",
        [0.0, 0.0, -32.0],
        [512.0, 512.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    map.blocks.push(blk(
        "micro",
        [32.0, 32.0, 0.0],
        [32.5, 32.5, 0.5],
        "DEV/DEV_MEASUREWALL01A",
    ));
    map.entities.push(
        Entity::point("bad_tree", "prop_static")
            .with_property("model", "models/props_foliage/lighttree04a.mdl")
            .with_property("origin", "128 128 0"),
    );
    map.entities.push(
        Entity::point("cliff0", "prop_static")
            .with_property("model", "models/nature/rockcliff_cluster01a.mdl")
            .with_property("skin", "0")
            .with_property("origin", "256 256 0"),
    );
    map.entities.push(
        Entity::point("spawn_imp", "emp_info_player_imp").with_property("origin", "192 192 -8"),
    );

    let tmp = TempDir::new("rescue");
    let vmf = tmp.0.join("defect.vmf");
    write_vmf(&map, &vmf).unwrap();
    let mut session = Session::import_vmf(&vmf).unwrap();
    let before_hash = canonical_map_hash(session.map());

    let (before_rep, phy_hulls) = analyze_bsp_rescue_offlock(session.map());
    assert!(before_rep.findings.len() >= 5, "{:?}", before_rep.findings);
    let opts = BspRescueOptions::default();
    let (precomputed, post_rep) = prepare_bsp_rescue_offlock(session.map(), &phy_hulls, &opts);
    assert!(!precomputed.is_empty());
    assert!(post_rep.findings.is_empty(), "{:?}", post_rep.findings);

    session
        .apply(&[Command::ApplyBspRescue(Box::new(BspRescueCmd {
            options: opts,
            phy_hulls: phy_hulls.clone(),
            precomputed_spawn_origins: None,
        }))])
        .unwrap();
    let direct_hash = canonical_map_hash(session.map());
    let (after_rep, _) = analyze_bsp_rescue_offlock(session.map());
    assert!(after_rep.findings.is_empty(), "{:?}", after_rep.findings);
    session.undo().unwrap();
    assert_eq!(canonical_map_hash(session.map()), before_hash);

    session
        .apply(&[Command::ApplyBspRescue(Box::new(BspRescueCmd {
            options: opts,
            phy_hulls,
            precomputed_spawn_origins: Some(precomputed),
        }))])
        .unwrap();
    assert_eq!(canonical_map_hash(session.map()), direct_hash);
    assert!(
        analyze_bsp_rescue_offlock(session.map())
            .0
            .findings
            .is_empty()
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn decompile_bsp_offlock_imports_into_session_cleanly() {
    let Some(game_dir) =
        discover_empires_game_dir().filter(|dir| discover_compiler_toolchain(dir).is_some())
    else {
        #[cfg(not(target_os = "windows"))]
        panic!("Empires game dir & native compilers required on Linux host");
        #[cfg(target_os = "windows")]
        return;
    };
    let tmp = TempDir::new("decompile");
    let vmf = tmp.0.join("p73_disp.vmf");
    write_vmf(&build_disp_room(), &vmf).unwrap();

    let compiled = compile_for_play(
        &vmf,
        &PlayCompileOptions {
            game_dir: Some(game_dir),
            profile: NativeCompileProfile::VbspOnly,
            vbsp_only: true,
            auto_pak: false,
            copy_to_game: false,
            reject_leaks: true,
            timeout_seconds: Some(120),
            ..PlayCompileOptions::default()
        },
    )
    .unwrap();
    assert!(compiled.success && !compiled.leaked, "{}", compiled.log);

    let bsp_path = compiled.bsp_path.as_deref().expect("compiled bsp_path");
    let out_vmf = tmp.0.join("p73_disp_out.vmf");
    let dec =
        decompile_bsp_offlock(bsp_path, Some(&out_vmf), &BspDecompileOptions::default()).unwrap();
    assert!(dec.stats.displacements >= 1, "{:?}", dec.stats);

    let session = Session::import_vmf(&dec.output_vmf_path).unwrap();
    let disp_count: usize = session
        .map()
        .blocks
        .iter()
        .map(|b| b.faces.iter().filter(|f| f.displacement.is_some()).count())
        .sum();
    assert!(disp_count >= 1);
}

#[test]
fn nav_verify_describe_and_isolated_deploy_guard() {
    let tmp = TempDir::new("nav_desc");
    let real_nav = omni_session::discover_dedicated_server(None)
        .map(|srv| srv.game_dir.join("maps").join("con_district402.nav"));
    if let Some(real_nav) = real_nav.filter(|p| p.is_file()) {
        assert!(
            verify_nav_file_offlock(&real_nav, &Map::new())
                .unwrap()
                .area_count
                > 100
        );
    }

    let mut bytes = Vec::new();
    for v in [0xFEED_FACEu32, 16, 0, 1024] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.push(1);
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&2u32.to_le_bytes());
    push_nav_area(
        &mut bytes,
        1,
        [0.0, 0.0, 0.0],
        [256.0, 256.0, 0.0],
        [&[], &[2], &[], &[]],
    );
    push_nav_area(
        &mut bytes,
        2,
        [256.0, 0.0, 0.0],
        [512.0, 256.0, 0.0],
        [&[], &[], &[], &[1]],
    );
    bytes.extend_from_slice(&0u32.to_le_bytes());
    let syn_nav = tmp.0.join("syn.nav");
    fs::write(&syn_nav, bytes).unwrap();

    let mut map = Map::new();
    map.entities
        .push(Entity::point("be", "emp_info_player_imp").with_property("origin", "128 128 0"));
    map.entities
        .push(Entity::point("nf", "emp_info_player_nf").with_property("origin", "384 128 0"));
    let syn_rep = verify_nav_file_offlock(&syn_nav, &map).unwrap();
    assert_eq!(
        (syn_rep.component_count, syn_rep.all_mutually_reachable),
        (1, true)
    );

    assert!(
        Session::describe(DescribeKind::Command, "rebase_map")
            .unwrap()
            .fields
            .iter()
            .any(|f| f.name == "delta_hu")
    );
    assert!(
        Session::describe(DescribeKind::Command, "apply_bsp_rescue")
            .unwrap()
            .fields
            .iter()
            .any(|f| f.name == "options")
    );

    let _ = discover_dedicated_server_summary(Some(&tmp.0));
    let stub_bsp = tmp.0.join("con_district402.bsp");
    fs::write(&stub_bsp, b"VBSP").unwrap();
    let refused = deploy_isolated_server_offlock(&IsolatedDeployRequest {
        target_root: tmp.0.join("iso"),
        map_name: "con_district402".into(),
        bsp_path: stub_bsp,
        nav_path: None,
        cfg_path: None,
        overview_txt_path: None,
        allow_overwrite_stock: false,
    });
    assert!(refused.is_err(), "stock map overwrite must be refused");

    let cancelled = run_isolated_bot_smoke_offlock_cancellable(
        &BotSmokeRequest {
            server: DedicatedServerInstall {
                root_dir: tmp.0.join("srv"),
                game_dir: tmp.0.join("srv").join("empires"),
                binary_path: tmp.0.join("srv").join("srcds_linux"),
                is_windows_binary: false,
            },
            map_name: "emp_test".into(),
            bsp_path: tmp.0.join("con_district402.bsp"),
            nav_path: None,
            deploy_root: Some(tmp.0.join("iso_smoke")),
            port: 27095,
            bot_quota: 4,
            timeout_seconds: 15,
            allow_overwrite_stock: false,
        },
        &AtomicBool::new(true),
    )
    .expect("pre-cancelled bot smoke returns report");
    assert!(!cancelled.success);
}
