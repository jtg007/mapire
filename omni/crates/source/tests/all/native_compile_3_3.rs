//! Paket 3.3 acceptance tests: pure-Rust native compiler (`vbsp`/`vvis`/`vrad` + `++`),
//! Compile profiles (`VBSP Only`, `Fast`, `Final LDR+HDR`, `Cordon Only`), live log streaming,
//! process-tree cancellation, BSP-Budget + VVIS-PVS + Edict telemetry, and Empires launch options.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::{Duration, Instant};

use glam::DVec3;
use omni_map::{Block, Entity, Map};
#[cfg(unix)]
use omni_source::{
    CompileCancelToken, CompileProgressEvent, CompilerRuntime, CompilerToolchain,
    NativeCompileOptions, run_native_compile_streaming,
};
use omni_source::{
    CustomCompileFlags, DisplayModeOption, GameLaunchOptions, NativeCompileProfile,
    PlayCompileOptions, VvisMode, build_compile_steps_with_flags, build_launch_plan_with_options,
    compile_for_play, discover_compiler_toolchain, discover_compiler_toolchain_with_override,
    discover_empires_game_dir, is_valid_bsp_file, slice_map_to_cordon, write_vmf,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("omni_p33c_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// On Linux host, live native compiler tests MUST execute unconditionally against real Empires.
/// On Windows/Wine cross-test targets without local Empires installation, skip cleanly.
fn require_real_empires_game_dir() -> Option<PathBuf> {
    if let Some(dir) = discover_empires_game_dir()
        && discover_compiler_toolchain(&dir).is_some()
    {
        return Some(dir);
    }
    #[cfg(not(target_os = "windows"))]
    panic!(
        "Empires game dir & native compilers must be available on Linux host for Paket 3.3 tests"
    );
    #[cfg(target_os = "windows")]
    {
        eprintln!("skipping live Empires native compiler test on Windows/Wine target");
        None
    }
}

fn build_lit_sealed_room(skyname: &str, wall_mat: &str) -> Map {
    let mut map = Map::sealed_test_room().expect("sealed test room");
    map.world_properties
        .insert("skyname".to_owned(), skyname.to_owned());
    if let Some(ceiling) = map.blocks.iter_mut().find(|b| b.id == "ceiling") {
        for f in &mut ceiling.faces {
            f.material = "TOOLS/TOOLSSKYBOX".to_owned();
        }
    }
    if let Some(wall) = map.blocks.iter_mut().find(|b| b.id == "wall_north") {
        for f in &mut wall.faces {
            f.material = wall_mat.to_owned();
        }
    }
    map.entities.push(
        Entity::point("sun_1", "light_environment")
            .with_property("origin", "192 128 128")
            .with_property("angles", "0 135 0")
            .with_property("pitch", "-45")
            .with_property("_light", "255 245 225 400")
            .with_property("_ambient", "150 175 210 140"),
    );
    map.entities.push(
        Entity::point("fog_1", "env_fog_controller")
            .with_property("origin", "192 96 96")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("farz", "49152"),
    );
    map.entities.push(
        Entity::point("be_spawn", "emp_info_player_imp").with_property("origin", "128 128 32"),
    );
    map.entities.push(
        Entity::point("nf_spawn", "emp_info_player_nf").with_property("origin", "256 128 32"),
    );
    map
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn live_native_fast_final_ldr_hdr_and_cordon_compile_on_real_empires_compilers() {
    let Some(game_dir) = require_real_empires_game_dir() else {
        return;
    };
    let tmp = TempDir::new("live_profiles");
    let map = build_lit_sealed_room("sky_day01_01", "DEV/DEV_MEASUREWALL01A");

    // 1. Fast profile (`vbsp` -> `vvis -fast` -> `vrad -ldr -fast`)
    let fast_vmf = tmp.path.join("p33_fast.vmf");
    write_vmf(&map, &fast_vmf).expect("write fast VMF");
    let fast = compile_for_play(
        &fast_vmf,
        &PlayCompileOptions {
            game_dir: Some(game_dir.clone()),
            profile: NativeCompileProfile::Fast,
            auto_pak: true,
            copy_to_game: false,
            ..PlayCompileOptions::default()
        },
    )
    .expect("run native Fast compile");
    assert!(
        fast.success && !fast.leaked && !fast.cancelled,
        "Fast compile failed (stage={}):\n{}",
        fast.stage,
        fast.log
    );
    assert_eq!(fast.steps_run, vec!["vbsp", "vvis", "vrad_ldr"]);
    let fast_bsp = fast.bsp_path.as_ref().expect("fast bsp path");
    assert!(is_valid_bsp_file(fast_bsp));
    let fast_tel = fast.telemetry.as_ref().expect("fast telemetry");
    assert_eq!(fast_tel.vvis.vvis_mode, VvisMode::Fast);
    assert!(fast_tel.vvis.portalclusters.unwrap_or(0) > 0);
    let fast_edicts = fast_tel.edicts.as_ref().expect("fast edict budget");
    assert!(fast_edicts.used_edicts > 0);
    assert!(fast_edicts.free_edicts >= 1200);
    let fast_budget = fast_tel.bsp_budget.as_ref().expect("fast bsp budget");
    assert!(!fast_budget.usages.is_empty());

    // 2. Final LDR+HDR profile (`vbsp` -> `vvis` full -> `vrad -ldr ...` -> `vrad -hdr ...`)
    let final_vmf = tmp.path.join("p33_final.vmf");
    write_vmf(&map, &final_vmf).expect("write final VMF");
    let final_res = compile_for_play(
        &final_vmf,
        &PlayCompileOptions {
            game_dir: Some(game_dir.clone()),
            profile: NativeCompileProfile::FinalLdrHdr,
            auto_pak: false,
            copy_to_game: false,
            ..PlayCompileOptions::default()
        },
    )
    .expect("run native FinalLdrHdr compile");
    assert!(
        final_res.success && !final_res.leaked,
        "Final LDR+HDR compile failed (stage={}):\n{}",
        final_res.stage,
        final_res.log
    );
    assert_eq!(
        final_res.steps_run,
        vec!["vbsp", "vvis", "vrad_ldr", "vrad_hdr"]
    );
    let final_tel = final_res.telemetry.as_ref().expect("final telemetry");
    assert_eq!(final_tel.vvis.vvis_mode, VvisMode::Full);
    assert!(final_tel.vvis.avg_pvs_visible_pct.is_some());

    // 3. Cordon Only profile (non-destructive cordon slice sealed with TOOLS/TOOLSSKYBOX)
    let mut cordon_map = map.clone();
    cordon_map.blocks.push(
        Block::from_aabb(
            "far_block",
            DVec3::new(2048.0, 0.0, 0.0),
            DVec3::new(2176.0, 128.0, 128.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .expect("far block"),
    );
    cordon_map.vmf_extra.cordon_raw = Some(
        "cordon\n{\n\t\"mins\" \"(16 16 0)\"\n\t\"maxs\" \"(368 240 160)\"\n\t\"active\" \"1\"\n}"
            .to_owned(),
    );
    let sliced = slice_map_to_cordon(&cordon_map, None).expect("slice cordon");
    assert!(!sliced.map.blocks.iter().any(|b| b.id == "far_block"));
    assert_eq!(
        cordon_map
            .blocks
            .iter()
            .filter(|b| b.id == "far_block")
            .count(),
        1
    );
    let cordon_vmf = tmp.path.join("p33_cordon.vmf");
    write_vmf(&sliced.map, &cordon_vmf).expect("write cordon VMF");
    let cordon_res = compile_for_play(
        &cordon_vmf,
        &PlayCompileOptions {
            game_dir: Some(game_dir),
            profile: NativeCompileProfile::CordonOnly,
            auto_pak: false,
            copy_to_game: false,
            ..PlayCompileOptions::default()
        },
    )
    .expect("run native CordonOnly compile");
    assert!(
        cordon_res.success && !cordon_res.leaked,
        "CordonOnly compile failed:\n{}",
        cordon_res.log
    );
    assert_eq!(cordon_res.steps_run, vec!["vbsp", "vvis", "vrad_ldr"]);
}

#[test]
fn native_streaming_compile_streams_lines_and_cancels_process_tree_cleanly() {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let tmp = TempDir::new("stream_cancel");
        let script = tmp.path.join("fake_vbsp");
        let child_pid_file = tmp.path.join("child.pid");
        let body = format!(
            "#!/bin/sh\necho 'VBSP_STREAM_READY'\nsleep 30 &\necho $! > \"{}\"\nwait\n",
            child_pid_file.display()
        );
        fs::write(&script, body).unwrap();
        let mut perms = fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).unwrap();

        let vmf = tmp.path.join("cancel_test.vmf");
        fs::write(&vmf, "").unwrap();
        let game_dir = tmp.path.join("empires");
        fs::create_dir_all(&game_dir).unwrap();
        fs::write(game_dir.join("gameinfo.txt"), "\"GameInfo\" {}\n").unwrap();

        let toolchain = CompilerToolchain {
            vbsp: script,
            vvis: None,
            vrad: None,
            is_plusplus: false,
            runtime: CompilerRuntime::Native,
            launcher: Vec::new(),
            env_overrides: Vec::new(),
        };

        let cancel = CompileCancelToken::new();
        let cancel_cb = cancel.clone();
        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        let events_cb = Arc::clone(&events);
        let started = Instant::now();

        let outcome = run_native_compile_streaming(
            &toolchain,
            &vmf,
            &game_dir,
            &NativeCompileOptions {
                profile: NativeCompileProfile::VbspOnly,
                ..NativeCompileOptions::default()
            },
            &cancel,
            &move |ev| {
                if let CompileProgressEvent::LogLine { line, .. } = ev {
                    events_cb.lock().unwrap().push(line.clone());
                    if line.contains("VBSP_STREAM_READY") {
                        std::thread::sleep(Duration::from_millis(80));
                        cancel_cb.cancel();
                    }
                }
            },
        )
        .expect("streaming compile returned outcome");

        assert!(outcome.cancelled, "expected cancelled outcome");
        assert!(!outcome.success);
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "cancellation must abort fast, took {:?}",
            started.elapsed()
        );
        assert!(
            events
                .lock()
                .unwrap()
                .iter()
                .any(|l| l.contains("VBSP_STREAM_READY")),
            "expected live streamed line before cancel"
        );
        #[cfg(target_os = "linux")]
        if let Ok(raw_pid) = fs::read_to_string(&child_pid_file)
            && let Ok(child_pid) = raw_pid.trim().parse::<u32>()
        {
            std::thread::sleep(Duration::from_millis(80));
            let proc_stat = PathBuf::from(format!("/proc/{child_pid}/stat"));
            if let Ok(stat) = fs::read_to_string(&proc_stat) {
                // Only zombie (`Z`) or absent is acceptable; running (`R`/`S`) means tree leaked.
                let state = stat
                    .rsplit_once(')')
                    .and_then(|(_, rest)| rest.split_whitespace().next())
                    .unwrap_or("");
                assert_eq!(
                    state, "Z",
                    "grandchild sleep process {child_pid} must be terminated by -pgid cancel (stat={stat})"
                );
            }
        }
    }
}

#[test]
fn plusplus_toolchain_discovery_posix_gameinfo_and_custom_flags_validation() {
    let tmp = TempDir::new("plusplus_disc");
    let game_dir = tmp.path.join("Empires").join("empires");
    let sdk_bin = tmp.path.join("custom_plusplus");
    fs::create_dir_all(&game_dir).unwrap();
    fs::create_dir_all(&sdk_bin).unwrap();

    let orig_gameinfo = "\"GameInfo\"\n{\n    FileSystem\n    {\n        SearchPaths\n        {\n            game+mod |gameinfo_path|materials_dir.vpk\n            game |all_source_engine_paths|hl2\\hl2_misc.vpk\n        }\n    }\n}\n";
    fs::write(game_dir.join("gameinfo.txt"), orig_gameinfo).unwrap();

    let (vbsp_name, vvis_name, vrad_name, magic): (&str, &str, &str, &[u8]) = if cfg!(windows) {
        ("vbsp++.exe", "vvis++.exe", "vrad++.exe", b"MZ\x90\x00")
    } else {
        ("vbsp++", "vvis++", "vrad++", b"\x7fELF\x02\x01\x01\x00")
    };
    for name in [vbsp_name, vvis_name, vrad_name] {
        let p = sdk_bin.join(name);
        fs::write(&p, magic).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&p).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&p, perms).unwrap();
        }
    }

    let tc = discover_compiler_toolchain_with_override(&game_dir, Some(&sdk_bin))
        .expect("discover ++ toolchain");
    assert!(tc.is_plusplus);
    assert!(tc.vvis.is_some());
    assert!(tc.vrad.is_some());

    let work_vmf = tmp.path.join("work").join("emp_test.vmf");
    fs::create_dir_all(work_vmf.parent().unwrap()).unwrap();
    fs::write(&work_vmf, "").unwrap();

    let flags = CustomCompileFlags {
        vbsp: "-threads 4 -luxelscale 16".to_owned(),
        vvis: "-threads 4".to_owned(),
        vrad: "-bounce 4".to_owned(),
    };
    let steps = build_compile_steps_with_flags(
        &tc,
        &work_vmf,
        &game_dir,
        NativeCompileProfile::FinalLdrHdr,
        &flags,
    )
    .expect("build ++ steps");
    assert_eq!(steps.len(), 4);
    assert!(steps[0].args.contains(&"-luxelscale".to_owned()));
    assert!(steps[2].args.contains(&"-ldr".to_owned()));
    assert!(
        steps[2]
            .args
            .contains(&"-StaticPropIndirectMode".to_owned())
    );
    assert!(steps[2].args.contains(&"-bounce".to_owned()));
    assert!(steps[3].args.contains(&"-hdr".to_owned()));

    #[cfg(not(windows))]
    {
        let staged = work_vmf
            .parent()
            .unwrap()
            .join(".omni_posix_gameinfo")
            .join("gameinfo.txt");
        let staged_text = fs::read_to_string(&staged).expect("staged POSIX gameinfo.txt");
        assert!(!staged_text.contains('\\'));
        assert!(!staged_text.contains("|gameinfo_path|"));
        assert_eq!(
            fs::read_to_string(game_dir.join("gameinfo.txt")).unwrap(),
            orig_gameinfo,
            "original gameinfo.txt must remain untouched"
        );
    }

    let bad = CustomCompileFlags {
        vbsp: "-threads 4; rm -rf /".to_owned(),
        ..CustomCompileFlags::default()
    };
    assert!(
        build_compile_steps_with_flags(&tc, &work_vmf, &game_dir, NativeCompileProfile::Fast, &bad)
            .is_err()
    );
}

#[test]
fn empires_launch_options_build_display_mode_resolution_steam_and_reject_injection() {
    let tmp = TempDir::new("launch_opts");
    let empires_root = tmp.path.join("Empires");
    let game_dir = empires_root.join("empires");
    fs::create_dir_all(&game_dir).unwrap();
    fs::write(empires_root.join("hl2.exe"), b"MZ").unwrap();
    // On Linux runners without Wine installed, `try_direct` needs a native launcher (`hl2.sh`)
    // so it does not fall back to `xdg-open steam://rungameid/...`.
    fs::write(empires_root.join("hl2.sh"), b"#!/bin/sh\n").unwrap();

    let borderless = build_launch_plan_with_options(
        &game_dir,
        "emp_fortress",
        &GameLaunchOptions {
            display_mode: DisplayModeOption::Borderless,
            width: Some(1920),
            height: Some(1080),
            extra_args: "-novid -console".to_owned(),
            prefer_steam: false,
        },
    )
    .expect("build direct borderless plan");
    assert!(borderless.args.contains(&"-game".to_owned()));
    assert!(borderless.args.contains(&"./empires".to_owned()));
    assert!(borderless.args.contains(&"-windowed".to_owned()));
    assert!(borderless.args.contains(&"-noborder".to_owned()));
    assert!(borderless.args.contains(&"-w".to_owned()));
    assert!(borderless.args.contains(&"1920".to_owned()));
    assert!(borderless.args.contains(&"-h".to_owned()));
    assert!(borderless.args.contains(&"1080".to_owned()));
    assert!(borderless.args.contains(&"-novid".to_owned()));
    assert!(
        borderless
            .env_overrides
            .iter()
            .any(|(k, v)| k == "SteamAppId" && v == "17740")
    );

    let bad_opts = GameLaunchOptions {
        extra_args: "-novid && whoami".to_owned(),
        ..GameLaunchOptions::default()
    };
    assert!(bad_opts.validate().is_err());
    assert!(build_launch_plan_with_options(&game_dir, "emp_fortress", &bad_opts).is_err());

    // Half-specified resolution (`width` without `height`) must be rejected cleanly.
    let half_res = GameLaunchOptions {
        width: Some(1920),
        height: None,
        ..GameLaunchOptions::default()
    };
    assert!(half_res.validate().is_err());
}

#[test]
fn cordon_starter_spawns_above_floor_normalizes_fog_and_parses_hammer_pp_cordons() {
    let mut starter = omni_source::create_empires_starter_map().expect("starter map");
    // Corrupt existing `env_fog_controller` to verify cordon enforces Hard Source Engine Rules.
    for ent in &mut starter.entities {
        if ent.classname.eq_ignore_ascii_case("env_fog_controller") {
            ent.properties.insert("farz".to_owned(), "-1".to_owned());
            ent.properties
                .insert("fogenable".to_owned(), "0".to_owned());
            ent.properties
                .insert("spawnflags".to_owned(), "0".to_owned());
        }
    }
    let sliced = slice_map_to_cordon(&starter, None).expect("slice starter");
    for cls in ["emp_info_player_imp", "emp_info_player_nf"] {
        let spawn = sliced
            .map
            .entities
            .iter()
            .find(|e| e.classname.eq_ignore_ascii_case(cls))
            .expect("synthesized cordon spawn");
        let orig = spawn.origin().expect("spawn origin");
        assert!(
            orig.z >= 16.0,
            "{cls} spawned inside/below starter_floor (z=0): origin={orig:?}"
        );
    }
    let fog = sliced
        .map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
        .expect("normalized fog controller");
    assert_eq!(
        fog.properties.get("fogenable").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        fog.properties.get("spawnflags").map(String::as_str),
        Some("1")
    );
    let farz: i64 = fog
        .properties
        .get("farz")
        .and_then(|v| v.parse().ok())
        .unwrap_or(-1);
    assert!(
        farz >= 49_152,
        "cordon fog farz must be >= 49152, got {farz}"
    );

    // Hammer++ `cordons_raw`: inactive trailing cordon must NOT overwrite active earlier cordon.
    let mut map = Map::sealed_test_room().expect("room");
    map.vmf_extra.cordons_raw = Some(
        "cordons\n{\n\t\"active\" \"1\"\n\tcordon\n\t{\n\t\t\"active\" \"1\"\n\t\tbox\n\t\t{\n\t\t\t\"mins\" \"(0 0 0)\"\n\t\t\t\"maxs\" \"(512 512 256)\"\n\t\t}\n\t}\n\tcordon\n\t{\n\t\t\"active\" \"0\"\n\t\tbox\n\t\t{\n\t\t\t\"mins\" \"(4000 4000 0)\"\n\t\t\t\"maxs\" \"(5000 5000 512)\"\n\t\t}\n\t}\n}"
            .to_owned(),
    );
    let bb = omni_source::parse_map_cordon_bounds(&map).expect("active Hammer++ cordon");
    assert_eq!(bb.min, DVec3::new(0.0, 0.0, 0.0));
    assert_eq!(bb.max, DVec3::new(512.0, 512.0, 256.0));
}

#[test]
fn telemetry_distinguishes_total_vs_average_clusters_and_flags_warnings() {
    let total_only_log = "200 portalclusters\n500 numportals\nTotal clusters visible: 28416\n";
    let vvis = omni_source::parse_vvis_telemetry(total_only_log, NativeCompileProfile::FinalLdrHdr);
    assert_eq!(vvis.portalclusters, Some(200));
    assert_eq!(vvis.avg_clusters_visible, None);
    assert_eq!(vvis.avg_pvs_visible_pct, None);

    let high_pvs_log = "200 portalclusters\n500 numportals\nTotal clusters visible: 28416\nAverage clusters visible: 140\n";
    let report =
        omni_source::build_compile_telemetry(high_pvs_log, None, NativeCompileProfile::FinalLdrHdr);
    assert_eq!(report.vvis.avg_clusters_visible, Some(140.0));
    assert_eq!(report.vvis.avg_pvs_visible_pct, Some(70.0));
    assert!(
        report.warnings.iter().any(|w| w.contains("70.0%")),
        "expected high-PVS warning, got {:?}",
        report.warnings
    );

    // Edict warning threshold (`free_edicts < 1200`).
    let mut ents = vec![vec![("classname".to_owned(), "worldspawn".to_owned())]];
    for i in 0..900 {
        ents.push(vec![
            ("classname".to_owned(), "prop_dynamic".to_owned()),
            ("targetname".to_owned(), format!("p_{i}")),
        ]);
    }
    let edicts = omni_source::analyze_entity_list_edict_budget(&ents);
    assert_eq!(edicts.used_edicts, 901);
    assert!(edicts.free_edicts < omni_source::EMPIRES_MIN_FREE_EDICTS_RECOMMENDED);
    assert_eq!(
        edicts
            .top_edict_classes
            .first()
            .map(|(c, n)| (c.as_str(), *n)),
        Some(("prop_dynamic", 900))
    );
}
