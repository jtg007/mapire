//! Integration tests for Raum 2 (MDL, native compiler, BSP pakfile), Raum 7 (3D skybox,
//! cubemaps, atmosphere), and Raum 8 (minimap overview, release versioner).

use glam::DVec3;
use omni_source::{
    AtmospherePreset, BSP_MAGIC, MIN_SAFE_FOG_FARZ, ModelLibrary, NativeCompileProfile,
    analyze_bsp_budget, apply_atmosphere_preset, build_3d_skybox_shell, build_compile_steps,
    bump_map_version, compute_minimap_overview, create_empires_starter_map,
    discover_compiler_toolchain, discover_empires_game_dir, export_vmf, generate_cubemap_grid,
    import_vmf, pack_files_into_bsp_bytes, read_bsp_pakfile_entries,
};

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn live_empires_models_vpk_mdl_inspection_and_compiler_discovery() {
    let Some(game_dir) = discover_empires_game_dir() else {
        if cfg!(windows) {
            return;
        }
        panic!("Empires game dir must be discoverable on Linux host");
    };

    let models = ModelLibrary::open_empires(&game_dir).expect("open Empires models VPK");
    let found = models.search_models("props", 20);
    assert!(!found.is_empty(), "expected .mdl entries in Empires VPKs");

    let mut inspected = 0usize;
    for mdl_path in &found {
        if let Ok(hdr) = models.inspect_model(mdl_path) {
            assert!((44..=49).contains(&hdr.version));
            assert!(hdr.skin_count >= 1);
            assert!(hdr.hull_max[0] >= hdr.hull_min[0]);
            inspected += 1;
            if inspected >= 5 {
                break;
            }
        }
    }
    assert!(
        inspected >= 3,
        "expected >= 3 real Empires .mdl headers parsed, got {inspected}"
    );

    let toolchain = discover_compiler_toolchain(&game_dir)
        .expect("Empires vbsp compiler must be discoverable on Linux host");
    let steps = build_compile_steps(
        &toolchain,
        std::path::Path::new("/tmp/emp_test_a1.vmf"),
        &game_dir,
        NativeCompileProfile::FinalLdrHdr,
    )
    .expect("build compile steps");
    assert_eq!(steps[0].stage, "vbsp");
    assert!(steps[0].args.iter().any(|a| a == "emp_test_a1.vmf"));
    eprintln!(
        "Inspected {inspected} real Empires .mdl headers; discovered compiler `{}` ({} compile steps)",
        toolchain.vbsp.display(),
        steps.len()
    );
}

#[test]
fn atmosphere_3d_skybox_cubemaps_overview_and_pakfile_pipeline() {
    let mut map = create_empires_starter_map().expect("starter");
    let sky_origin = DVec3::new(0.0, 0.0, 4096.0);

    for preset in [
        AtmospherePreset::AlpineNoon,
        AtmospherePreset::OvercastTactical,
        AtmospherePreset::DuskAssault,
        AtmospherePreset::DesertSun,
    ] {
        apply_atmosphere_preset(&mut map, preset, Some(sky_origin));
        let fog = map
            .entities
            .iter()
            .find(|e| e.classname == "env_fog_controller")
            .expect("fog");
        let sky = map
            .entities
            .iter()
            .find(|e| e.classname == "sky_camera")
            .expect("sky_camera");
        assert_eq!(
            fog.properties.get("fogenable").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            fog.properties.get("spawnflags").map(String::as_str),
            Some("1")
        );
        let farz: u32 = fog.properties.get("farz").unwrap().parse().unwrap();
        assert!(farz >= MIN_SAFE_FOG_FARZ);
        // Hard Source Engine Rule: undivided fog distances on sky_camera
        assert_eq!(
            sky.properties.get("fogstart"),
            fog.properties.get("fogstart")
        );
        assert_eq!(sky.properties.get("fogend"), fog.properties.get("fogend"));
    }

    let shell = build_3d_skybox_shell(sky_origin, 512.0, 32.0).expect("3d skybox shell");
    map.blocks.extend(shell);
    let cubemaps = generate_cubemap_grid(&map, 1024.0, 64.0);
    assert!(!cubemaps.is_empty());
    map.entities.extend(cubemaps);

    let vmf = export_vmf(&map).expect("export map with 3d skybox + cubemaps");
    let reloaded = import_vmf(&vmf).expect("reimport");
    assert_eq!(reloaded.blocks.len(), map.blocks.len());

    // Raum 8 overview + version bump + pakfile pack into synthetic BSP
    let next_name = bump_map_version("emp_alpine_fortress_a1");
    assert_eq!(next_name, "emp_alpine_fortress_a2");
    let overview = compute_minimap_overview(&map, &next_name);
    let overview_txt = overview.to_resource_txt();
    let txt_path = format!("resource/maps/{next_name}.txt");

    let mut synth_bsp = vec![0u8; 8 + 64 * 16 + 4];
    synth_bsp[0..4].copy_from_slice(BSP_MAGIC);
    synth_bsp[4..8].copy_from_slice(&20i32.to_le_bytes());

    let packed_bsp = pack_files_into_bsp_bytes(&synth_bsp, &[(&txt_path, overview_txt.as_bytes())])
        .expect("pack overview into BSP");
    let budget = analyze_bsp_budget(&packed_bsp).expect("analyze packed BSP");
    assert!(budget.pakfile_bytes >= overview_txt.len());

    let entries = read_bsp_pakfile_entries(&packed_bsp).expect("read pakfile");
    assert_eq!(
        entries.get(&txt_path).map(Vec::as_slice),
        Some(overview_txt.as_bytes())
    );
}
