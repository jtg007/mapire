//! Phase 7, Paket 7.3 acceptance tests for `omni-source`:
//! 1. Real `vbsp++` -> pure-Rust BSP decompile -> re-compile Displacement map (zero offset & leak).
//! 2. Real `vbsp++` on a smart-rebased (`+2048, -1536, +256`) Power-3 Displacement room.
//! 3. Real Empires `con_district402.nav` v16/sub0 parse + synthetic 2-island connectivity audit.
//! 4. Dedicated server discovery, isolated deploy staging, arg builder & smoke log classifier.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity, Map, apply_smart_rebase_to_map};
use omni_source::{
    BotSmokeLevel, BotSmokeRequest, BspDecompileOptions, DedicatedServerInstall,
    IsolatedDeployRequest, NativeCompileProfile, PlayCompileOptions, PlayCompileResult,
    analyze_srcds_smoke_log, compile_for_play, decompile_bsp_to_vmf, discover_compiler_toolchain,
    discover_dedicated_server, discover_empires_game_dir, plan_bot_smoke_args, read_nav_bytes,
    read_nav_file, read_vmf, stage_isolated_server_deploy, verify_nav_mesh_for_map, write_vmf,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("omni_p73_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn require_empires() -> Option<PathBuf> {
    if let Some(dir) = discover_empires_game_dir()
        && discover_compiler_toolchain(&dir).is_some()
    {
        return Some(dir);
    }
    #[cfg(not(target_os = "windows"))]
    panic!("Empires game dir & native compilers required on Linux host for Paket 7.3");
    #[cfg(target_os = "windows")]
    None
}

fn vbsp_only(vmf: &Path, game_dir: &Path) -> PlayCompileResult {
    compile_for_play(
        vmf,
        &PlayCompileOptions {
            game_dir: Some(game_dir.to_path_buf()),
            profile: NativeCompileProfile::VbspOnly,
            vbsp_only: true,
            auto_pak: false,
            copy_to_game: false,
            reject_leaks: true,
            timeout_seconds: Some(120),
            ..PlayCompileOptions::default()
        },
    )
    .expect("vbsp++ invocation")
}

fn blk(id: &str, mn: [f64; 3], mx: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(mn), DVec3::from_array(mx), mat).expect("box")
}

/// Build a sealed room with a sculpted Power-3 Displacement floor peaking `+48 HU` at `(r=2, c=6)`,
/// a `func_detail` block, a `func_door` brush entity, `light_environment`, and fog controller.
fn build_displacement_room() -> (Map, DVec3) {
    let mut map = Map::new();
    let (wall, sky, floor) = (
        "DEV/DEV_MEASUREWALL01A",
        "TOOLS/TOOLSSKYBOX",
        "DEV/DEV_MEASUREGENERIC01B",
    );
    let shell = [
        ("bot", [-32.0, -32.0, -96.0], [544.0, 544.0, -64.0], wall),
        ("top", [-32.0, -32.0, 256.0], [544.0, 544.0, 288.0], sky),
        ("w", [-32.0, -32.0, -64.0], [0.0, 544.0, 256.0], wall),
        ("e", [512.0, -32.0, -64.0], [544.0, 544.0, 256.0], wall),
        ("s", [0.0, -32.0, -64.0], [512.0, 0.0, 256.0], wall),
        ("n", [0.0, 512.0, -64.0], [512.0, 544.0, 256.0], wall),
    ];
    for (id, mn, mx, mat) in shell {
        map.blocks.push(blk(id, mn, mx, mat));
    }

    let mut disp_blk = blk("disp_floor", [0.0, 0.0, -32.0], [512.0, 512.0, 0.0], floor);
    let mut grid = DisplacementGrid::flat(3, [0.0, 0.0, 0.0]).expect("power 3 grid");
    let (peak_r, peak_c, side) = (2usize, 6usize, grid.side());
    for r in 0..side {
        for c in 0..side {
            let d2 = (r as f64 - peak_r as f64).powi(2) + (c as f64 - peak_c as f64).powi(2);
            let h = 48.0 * (-d2 / 2.5).exp();
            let i = grid.idx(r, c);
            grid.normals[i] = [0.0, 0.0, 1.0];
            grid.distances[i] = h;
            grid.alphas[i] = (h / 48.0 * 255.0) as f32;
        }
    }
    let recon = disp_blk.reconstruct().expect("reconstruct disp");
    let top = recon.faces.iter().find(|f| f.normal_out.z > 0.9).unwrap();
    let (pos, _) = grid
        .eval_world_positions(&top.vertices, top.normal_out)
        .unwrap();
    let expected_peak = pos[grid.idx(peak_r, peak_c)];
    disp_blk
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .displacement = Some(Arc::new(grid));
    map.blocks.push(disp_blk);

    let mut fd = Entity::point("detail_1", "func_detail");
    fd.blocks
        .push(blk("fd_b", [64.0, 64.0, 0.0], [128.0, 128.0, 64.0], wall));
    map.entities.push(fd);

    let mut door = Entity::point("door_1", "func_door")
        .with_property("targetname", "test_door")
        .with_property("speed", "100")
        .with_property("wait", "4")
        .with_property("movedir", "0 90 0");
    door.blocks.push(blk(
        "door_b",
        [200.0, 384.0, 16.0],
        [280.0, 400.0, 112.0],
        wall,
    ));
    map.entities.push(door);

    map.entities.push(
        Entity::point("sun_1", "light_environment")
            .with_property("origin", "256 256 180")
            .with_property("angles", "0 135 0")
            .with_property("pitch", "-45")
            .with_property("_light", "255 245 225 400")
            .with_property("_ambient", "150 175 210 140"),
    );
    map.entities.push(
        Entity::point("fog_1", "env_fog_controller")
            .with_property("origin", "256 256 128")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("farz", "49152"),
    );
    map.entities
        .push(Entity::point("be_1", "emp_info_player_imp").with_property("origin", "96 256 96"));
    map.entities
        .push(Entity::point("nf_1", "emp_info_player_nf").with_property("origin", "416 256 96"));
    (map, expected_peak)
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn real_vbsp_decompile_and_recompile_displacement_map_zero_offset_zero_leak() {
    let Some(game_dir) = require_empires() else {
        return;
    };
    let tmp = TempDir::new("decompile_rt");
    let (map, expected_peak) = build_displacement_room();
    let src_vmf = tmp.0.join("p73_src.vmf");
    write_vmf(&map, &src_vmf).expect("write source vmf");

    let c1 = vbsp_only(&src_vmf, &game_dir);
    assert!(c1.success && !c1.leaked, "compile1 failed: {}", c1.log);
    let bsp1 = c1.bsp_path.expect("bsp1 path");

    let dec_vmf = tmp.0.join("p73_decompiled.vmf");
    let dec = decompile_bsp_to_vmf(&bsp1, &dec_vmf, &BspDecompileOptions::default())
        .expect("decompile bsp");
    assert!(
        dec.stats.displacements >= 1 && dec.stats.detail_entities >= 1,
        "{:?}",
        dec.stats
    );

    let dec_map = read_vmf(&dec_vmf).expect("read decompiled vmf");
    assert!(
        dec_map
            .entities
            .iter()
            .any(|e| e.classname == "func_detail" && !e.blocks.is_empty())
    );
    assert!(
        dec_map
            .entities
            .iter()
            .any(|e| e.classname == "func_door" && !e.blocks.is_empty())
    );
    assert!(
        dec_map
            .entities
            .iter()
            .any(|e| e.classname == "light_environment")
    );

    let peak = dec_map
        .blocks
        .iter()
        .find_map(|b| {
            let d = b.faces.iter().find_map(|f| f.displacement.as_ref())?;
            assert_eq!(d.power, 3, "displacement power must stay 3");
            let recon = b.reconstruct().ok()?;
            let rf = recon.faces.iter().find(|rf| rf.normal_out.z > 0.9)?;
            let (pos, _) = d.eval_world_positions(&rf.vertices, rf.normal_out)?;
            pos.into_iter().max_by(|a, b| a.z.total_cmp(&b.z))
        })
        .expect("reconstructed displacement peak");
    assert!(
        (peak - expected_peak).abs().max_element() <= 1.0,
        "got {peak:?} vs {expected_peak:?}"
    );

    let c2 = vbsp_only(&dec_vmf, &game_dir);
    assert!(c2.success && !c2.leaked, "re-compile failed: {}", c2.log);
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn real_vbsp_rebased_displacement_room_compiles_cleanly() {
    let Some(game_dir) = require_empires() else {
        return;
    };
    let tmp = TempDir::new("rebase_disp");
    let (mut map, _) = build_displacement_room();
    let plan = apply_smart_rebase_to_map(&mut map, [2048.0, -1536.0, 256.0]).expect("smart rebase");
    assert!(
        plan.displacements_shifted >= 1 && plan.entities_shifted >= 4,
        "{plan:?}"
    );
    let rebased_vmf = tmp.0.join("p73_rebased.vmf");
    write_vmf(&map, &rebased_vmf).expect("write rebased vmf");
    let c = vbsp_only(&rebased_vmf, &game_dir);
    assert!(c.success && !c.leaked, "rebased compile failed: {}", c.log);
}

fn push_area(buf: &mut Vec<u8>, id: u32, nw: [f32; 3], se: [f32; 3], dirs: [&[u32]; 4]) {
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
    buf.push(0); // hiding spots
    buf.extend_from_slice(&0u32.to_le_bytes()); // encounters
    buf.extend_from_slice(&0u16.to_le_bytes()); // place id
    buf.extend_from_slice(&[0u8; 8 + 8 + 16 + 4 + 4]); // ladders + times + light + vis + inherit
}

#[test]
fn nav_reader_handles_real_empires_nav_and_synthetic_two_island_audit() {
    let real_nav = omni_source::discover_dedicated_server(None)
        .map(|srv| srv.game_dir.join("maps").join("con_district402.nav"));
    if let Some(real_nav) = real_nav.filter(|p| p.is_file()) {
        let nav = read_nav_file(&real_nav).expect("parse real con_district402.nav");
        assert_eq!((nav.version, nav.subversion), (16, 0));
        assert!(nav.areas.len() > 100, "got {}", nav.areas.len());
    }

    let mut bytes = Vec::new();
    for v in [0xFEED_FACEu32, 16, 0, 1024] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.push(1);
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&3u32.to_le_bytes());
    push_area(
        &mut bytes,
        1,
        [0.0, 0.0, 0.0],
        [256.0, 256.0, 0.0],
        [&[], &[2], &[], &[]],
    );
    push_area(
        &mut bytes,
        2,
        [256.0, 0.0, 0.0],
        [512.0, 256.0, 0.0],
        [&[], &[], &[], &[1]],
    );
    push_area(
        &mut bytes,
        3,
        [2048.0, 0.0, 0.0],
        [2304.0, 256.0, 0.0],
        [&[], &[], &[], &[]],
    );
    bytes.extend_from_slice(&0u32.to_le_bytes());

    let mesh = read_nav_bytes(&bytes).expect("parse synthetic nav");
    assert_eq!(mesh.areas.len(), 3);
    assert!(read_nav_bytes(&bytes[..bytes.len() - 1]).is_err());
    let mut trailing = bytes.clone();
    trailing.push(0xAA);
    assert!(read_nav_bytes(&trailing).is_err());

    let mut map = Map::new();
    map.entities
        .push(Entity::point("be", "emp_info_player_imp").with_property("origin", "128 128 0"));
    map.entities
        .push(Entity::point("nf", "emp_info_player_nf").with_property("origin", "384 128 0"));
    map.entities
        .push(Entity::point("iso", "emp_resource_point").with_property("origin", "2176 128 0"));
    map.entities
        .push(Entity::point("far", "emp_cap_point").with_property("origin", "5000 5000 0"));

    let rep = verify_nav_mesh_for_map(&mesh, &map);
    assert_eq!((rep.component_count, rep.component_sizes), (2, vec![2, 1]));
    assert!(!rep.all_mutually_reachable);
    assert!(
        rep.pairs
            .iter()
            .any(|p| p.a.contains("(be)") && p.b.contains("(nf)") && p.mutually_reachable())
    );
    assert!(rep.far_points.iter().any(|n| n.contains("(far)")));
    assert!(
        rep.disconnected_pairs
            .iter()
            .any(|(a, b)| a.contains("(be)") && b.contains("(iso)"))
    );
}

#[test]
fn dedicated_server_discovery_isolated_deploy_and_smoke_log_classifier() {
    let tmp = TempDir::new("srcds_deploy");
    let srv_root = tmp.0.join("srv");
    fs::create_dir_all(srv_root.join("empires")).unwrap();
    fs::write(srv_root.join("empires/gameinfo.txt"), "GameInfo {}").unwrap();
    fs::write(srv_root.join("srcds_linux"), b"stub").unwrap();
    assert_eq!(
        discover_dedicated_server(Some(&srv_root)).unwrap().root_dir,
        srv_root
    );

    let (bsp, nav, cfg, txt) = (
        tmp.0.join("emp_t.bsp"),
        tmp.0.join("emp_t.nav"),
        tmp.0.join("emp_t.cfg"),
        tmp.0.join("emp_t.txt"),
    );
    fs::write(&bsp, b"VBSP_STUB").unwrap();
    fs::write(&nav, b"NAV_STUB").unwrap();
    fs::write(&cfg, b"mp_timelimit 30").unwrap();
    fs::write(&txt, b"\"emp_t\" {}").unwrap();

    let deploy = tmp.0.join("isolated");
    let staged = stage_isolated_server_deploy(&IsolatedDeployRequest {
        target_root: deploy.clone(),
        map_name: "emp_t".to_owned(),
        bsp_path: bsp.clone(),
        nav_path: Some(nav),
        cfg_path: Some(cfg),
        overview_txt_path: Some(txt),
        allow_overwrite_stock: false,
    })
    .expect("stage deploy");
    assert_eq!(staged.staged_files.len(), 4);
    assert!(staged.total_bytes > 0 && deploy.join("empires/maps/emp_t.bsp").is_file());
    assert!(
        stage_isolated_server_deploy(&IsolatedDeployRequest {
            target_root: deploy.clone(),
            map_name: "con_district402".to_owned(),
            bsp_path: bsp.clone(),
            nav_path: None,
            cfg_path: None,
            overview_txt_path: None,
            allow_overwrite_stock: false,
        })
        .is_err()
    );

    let args = plan_bot_smoke_args(&BotSmokeRequest {
        server: DedicatedServerInstall {
            root_dir: srv_root.clone(),
            game_dir: srv_root.join("empires"),
            binary_path: srv_root.join("srcds_linux"),
            is_windows_binary: false,
        },
        map_name: "emp_t".to_owned(),
        bsp_path: bsp,
        nav_path: None,
        deploy_root: Some(deploy),
        port: 27099,
        bot_quota: 8,
        timeout_seconds: 10,
        allow_overwrite_stock: false,
    });
    for req in [
        "-game",
        "empires",
        "+map",
        "emp_t",
        "-port",
        "27099",
        "-norestart",
        "-console",
        "+sv_lan",
        "+bot_quota",
        "8",
    ] {
        assert!(args.iter().any(|a| a == req), "missing `{req}` in {args:?}");
    }

    let ok = analyze_srcds_smoke_log(
        "Loading map \"emp_t\"\nMapEntity_ParseAllEntities\nEmpires game rules initialized\nBot Alpha connected\n",
        "emp_t",
    );
    assert!(ok.success && ok.level == BotSmokeLevel::BotsActive && ok.fatal_errors.is_empty());

    let bad = analyze_srcds_smoke_log(
        "Couldn't find map \"emp_t\"\nHost_Error: server crashed with Segmentation fault\n",
        "emp_t",
    );
    assert!(!bad.success);
    assert!(bad.fatal_errors.iter().any(|d| d.code == "map_not_found"));
    assert!(bad.fatal_errors.iter().any(|d| d.code == "server_crash"));
}
