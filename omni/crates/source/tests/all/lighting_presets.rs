//! End-to-end tests for selectable AAA baked lighting (`vrad++` / stock `vrad`),
//! BSP `LUMP_LIGHTING`/`LUMP_LIGHTING_HDR` telemetry, soft-sun atmosphere presets,
//! and real `vbsp++`/`vvis++`/`vrad++` compilation.

use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{Entity, LightmapQualityPreset, Map};
use omni_source::{
    AtmospherePreset, BSP_LUMP_COUNT, BSP_MAGIC, CompileLightingOptions, CompilerRuntime,
    CompilerToolchain, CustomCompileFlags, FgdCatalog, HIGH_LIGHTMAP_PASS_WARNING_MB,
    LUMP_ENTITIES, LUMP_LIGHTING, LUMP_LIGHTING_HDR, LightingQualityPreset, NativeCompileProfile,
    PlayCompileOptions, PropIndirectMode, analyze_bsp_budget, apply_atmosphere_preset,
    build_compile_steps_with_lighting, build_compile_telemetry, compile_for_play,
    discover_compiler_toolchain, discover_empires_game_dir, write_vmf,
};

fn build_synthetic_bsp_with_lightmaps(ldr_bytes: usize, hdr_bytes: usize) -> Vec<u8> {
    let header_size = 8 + BSP_LUMP_COUNT * 16 + 4;
    let ent_text = b"{\n\"classname\" \"worldspawn\"\n}\n";
    let mut data = vec![0u8; header_size];
    data[0..4].copy_from_slice(BSP_MAGIC);
    data[4..8].copy_from_slice(&20i32.to_le_bytes());

    let mut append_lump = |lump_idx: usize, payload: &[u8]| {
        let offset = data.len() as u32;
        let len = payload.len() as u32;
        data.extend_from_slice(payload);
        while !data.len().is_multiple_of(4) {
            data.push(0);
        }
        let base = 8 + lump_idx * 16;
        data[base..base + 4].copy_from_slice(&offset.to_le_bytes());
        data[base + 4..base + 8].copy_from_slice(&len.to_le_bytes());
    };

    append_lump(LUMP_ENTITIES, ent_text);
    if ldr_bytes > 0 {
        append_lump(LUMP_LIGHTING, &vec![0u8; ldr_bytes]);
    }
    if hdr_bytes > 0 {
        append_lump(LUMP_LIGHTING_HDR, &vec![0u8; hdr_bytes]);
    }
    data
}

#[test]
fn all_lighting_presets_gate_plusplus_flags_and_respect_stock_fallback() {
    let pp_tc = CompilerToolchain {
        vbsp: PathBuf::from("/sdk/vbsp++"),
        vvis: Some(PathBuf::from("/sdk/vvis++")),
        vrad: Some(PathBuf::from("/sdk/vrad++")),
        is_plusplus: true,
        runtime: CompilerRuntime::Native,
        launcher: Vec::new(),
        env_overrides: Vec::new(),
    };
    let stock_tc = CompilerToolchain {
        vbsp: PathBuf::from("/sdk/vbsp.exe"),
        vvis: Some(PathBuf::from("/sdk/vvis.exe")),
        vrad: Some(PathBuf::from("/sdk/vrad.exe")),
        is_plusplus: false,
        runtime: CompilerRuntime::Wine,
        launcher: vec!["wine".to_owned()],
        env_overrides: Vec::new(),
    };

    let ultra = CompileLightingOptions {
        preset: Some(LightingQualityPreset::UltraCinematic),
        lightmap_preset: LightmapQualityPreset::AaaBalanced,
        soft_sun_deg: Some(2.5),
        ..CompileLightingOptions::default()
    };
    let pp_steps = build_compile_steps_with_lighting(
        &pp_tc,
        Path::new("/tmp/emp_aaa.vmf"),
        Path::new("/games/Empires/empires"),
        NativeCompileProfile::FinalLdrHdr,
        &CustomCompileFlags::default(),
        None,
        &[],
        &ultra,
    )
    .expect("pp ultra steps");
    assert_eq!(pp_steps.len(), 4);
    for pass in [&pp_steps[2], &pp_steps[3]] {
        for flag in [
            "-final",
            "-ao",
            "-aoradius",
            "56",
            "-aoscale",
            "0.7",
            "-softsun",
            "2.5",
            "-propambient",
            "-worldtextureshadows",
            "-translucentshadows",
            "-extrasky",
            "16",
            "-extrasoft",
            "8",
            "-StaticPropSampleScale",
            "8",
            "-aofacesamples",
            "128",
            "-aopropsamples",
            "48",
        ] {
            assert!(
                pass.args.iter().any(|a| a == flag),
                "missing `{flag}` in ultra pass: {:?}",
                pass.args
            );
        }
    }

    let stock_steps = build_compile_steps_with_lighting(
        &stock_tc,
        Path::new("/tmp/emp_aaa.vmf"),
        Path::new("/games/Empires/empires"),
        NativeCompileProfile::FinalLdrHdr,
        &CustomCompileFlags::default(),
        None,
        &[],
        &ultra,
    )
    .expect("stock ultra steps");
    assert_eq!(stock_steps.len(), 4);
    assert!(stock_steps[2].args.contains(&"-final".to_owned()));
    assert!(
        !stock_steps[2].args.contains(&"-ao".to_owned()),
        "stock VRAD must never receive -ao"
    );
    assert!(
        !stock_steps[2].args.contains(&"-softsun".to_owned()),
        "stock VRAD must never receive -softsun"
    );

    // Granular override test: explicit Modern vs OrangeBox prop bounce.
    let custom = CompileLightingOptions {
        preset: Some(LightingQualityPreset::Standard),
        prop_indirect_mode: Some(PropIndirectMode::OrangeBox),
        ambient_occlusion: Some(false),
        ..CompileLightingOptions::default()
    };
    let custom_steps = build_compile_steps_with_lighting(
        &pp_tc,
        Path::new("/tmp/emp_aaa.vmf"),
        Path::new("/games/Empires/empires"),
        NativeCompileProfile::Fast,
        &CustomCompileFlags::default(),
        None,
        &[],
        &custom,
    )
    .expect("custom steps");
    assert!(!custom_steps[2].args.contains(&"-ao".to_owned()));
    assert!(
        custom_steps[2]
            .args
            .windows(2)
            .any(|w| w == ["-StaticPropIndirectMode", "2"])
    );
}

#[test]
fn bsp_telemetry_measures_ldr_hdr_lightmap_lumps_and_warns_above_threshold() {
    let small_bsp = build_synthetic_bsp_with_lightmaps(2 * 1024 * 1024, 2 * 1024 * 1024);
    let small_budget = analyze_bsp_budget(&small_bsp).expect("small budget");
    assert_eq!(small_budget.lightmap_ldr_bytes, 2 * 1024 * 1024);
    assert_eq!(small_budget.lightmap_hdr_bytes, 2 * 1024 * 1024);
    assert_eq!(small_budget.estimated_lightmap_pages(), 1);
    assert!(small_budget.lightmap_max_pass_mb() < HIGH_LIGHTMAP_PASS_WARNING_MB);

    // Write a heavy BSP (> 32 MiB per pass) to verify telemetry warning + headline.
    let tmp = std::env::temp_dir().join(format!("omni_lm_heavy_{}.bsp", std::process::id()));
    let heavy_pass = 36 * 1024 * 1024;
    let heavy_bsp = build_synthetic_bsp_with_lightmaps(heavy_pass, heavy_pass);
    fs::write(&tmp, &heavy_bsp).unwrap();
    let report = build_compile_telemetry("", Some(&tmp), NativeCompileProfile::FinalLdrHdr);
    let _ = fs::remove_file(&tmp);

    assert!(
        report.headline.contains("LM 72.0 MB (~18p)"),
        "expected lightmap metric in headline, got: {}",
        report.headline
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("Heavy lightmaps")),
        "expected heavy lightmap warning, got: {:?}",
        report.warnings
    );
}

#[test]
fn atmosphere_presets_set_soft_sun_spread_and_fgd_exposes_vrad_plusplus_entities() {
    let mut map = Map::sealed_test_room().expect("room");
    for (preset, expected_spread) in [
        (AtmospherePreset::AlpineNoon, "2.0"),
        (AtmospherePreset::OvercastTactical, "6.0"),
        (AtmospherePreset::DuskAssault, "3.0"),
        (AtmospherePreset::DesertSun, "1.5"),
    ] {
        apply_atmosphere_preset(&mut map, preset, None);
        let sun = map
            .entities
            .iter()
            .find(|e| e.classname == "light_environment")
            .expect("light_environment");
        assert_eq!(
            sun.properties.get("SunSpreadAngle").map(String::as_str),
            Some(expected_spread)
        );
        let shadow = map
            .entities
            .iter()
            .find(|e| e.classname == "shadow_control")
            .expect("shadow_control");
        assert_eq!(
            shadow.properties["angles"],
            omni_map::shadow_angles_for_sun(sun),
            "shadows fall like the sunlight"
        );
    }

    let fgd = FgdCatalog::builtin_fallback();
    assert!(
        fgd.get("light")
            .unwrap()
            .property("_light_radius")
            .is_some()
    );
    assert!(
        fgd.get("light_spot")
            .unwrap()
            .property("_light_radius")
            .is_some()
    );
    assert!(
        fgd.get("light_projected")
            .unwrap()
            .property("texturename")
            .is_some()
    );
    assert!(
        fgd.get("light_directional")
            .unwrap()
            .property("SunSpreadAngle")
            .is_some()
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn real_vrad_plusplus_compiles_aaa_baked_and_ultra_with_ldr_hdr_lightmaps() {
    let Some(game_dir) = discover_empires_game_dir() else {
        return;
    };
    let Some(tc) = discover_compiler_toolchain(&game_dir) else {
        return;
    };
    if !tc.is_plusplus {
        return;
    }

    let tmp_dir = std::env::temp_dir().join(format!("omni_real_aaa_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    let mut map = Map::sealed_test_room().expect("sealed room");
    map.entities.push(
        Entity::point("sun", "light_environment")
            .with_property("origin", "0 0 96")
            .with_property("angles", "0 135 0")
            .with_property("pitch", "-45")
            .with_property("_light", "255 240 210 400")
            .with_property("_ambient", "140 165 200 180")
            .with_property("SunSpreadAngle", "2.0"),
    );
    let vmf = tmp_dir.join("aaa_room.vmf");
    write_vmf(&map, &vmf).unwrap();

    for preset in [
        LightingQualityPreset::AaaBaked,
        LightingQualityPreset::UltraCinematic,
    ] {
        let opts = PlayCompileOptions {
            game_dir: Some(game_dir.clone()),
            profile: NativeCompileProfile::FinalLdrHdr,
            lighting: CompileLightingOptions::from_preset(
                preset,
                LightmapQualityPreset::KeepManual,
            ),
            auto_pak: false,
            copy_to_game: false,
            ..PlayCompileOptions::default()
        };
        let res = compile_for_play(&vmf, &opts).expect("compile_for_play");
        assert!(
            res.success,
            "real vrad++ failed for preset `{}`:\n{}",
            preset.as_str(),
            res.log
        );
        let budget = res
            .telemetry
            .as_ref()
            .and_then(|t| t.bsp_budget.as_ref())
            .expect("bsp budget");
        assert!(
            budget.lightmap_ldr_bytes > 0 && budget.lightmap_hdr_bytes > 0,
            "expected non-zero LDR & HDR lightmap lumps for `{}`, got ldr={} hdr={}",
            preset.as_str(),
            budget.lightmap_ldr_bytes,
            budget.lightmap_hdr_bytes
        );
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}
