//! Integration tests for Paket 2.4 (Empires starter + Play/.lin), 2.5 (VPK/VMT/VTF/DXT),
//! and 2.6 (`empires.fgd` catalog).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_map::Map;
use omni_source::{
    FgdCatalog, MAX_ESSENTIAL_FIELDS, MaterialLibrary, PlayCompileOptions, VbspCheckOptions,
    check_vmf_seal, compile_for_play, create_empires_starter_map, discover_empires_game_dir,
    write_vmf,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("omni_emp_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn skip_external_python_on_wine() -> bool {
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
    #[cfg(target_os = "windows")]
    {
        let has_native_compiler = omni_source::discover_empires_game_dir()
            .and_then(|dir| omni_source::discover_compiler_toolchain(&dir))
            .is_some();
        if !has_native_compiler {
            eprintln!("skipping live native VBSP test on Windows/Wine");
            return true;
        }
        false
    }
}

fn skip_local_empires_on_wine() -> bool {
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
    #[cfg(target_os = "windows")]
    {
        if discover_empires_game_dir().is_none() {
            eprintln!("skipping local Empires VPK/FGD test on Windows/Wine");
            return true;
        }
        false
    }
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn empires_starter_map_exports_and_passes_real_vbsp_without_leaks() {
    let map = create_empires_starter_map().expect("create starter map");
    let tmp = TempDirGuard::new("starter_vbsp");
    let vmf_path = tmp.dir.join("emp_starter_test.vmf");
    write_vmf(&map, &vmf_path).expect("write starter VMF");

    // Always verify pure-Rust VMF import round-trip on both Linux and Wine.
    let reloaded = omni_source::read_vmf(&vmf_path).expect("reload starter VMF");
    assert_eq!(reloaded.blocks.len(), 6);
    assert_eq!(reloaded.entities.len(), map.entities.len());

    if skip_external_python_on_wine() {
        return;
    }

    let res = check_vmf_seal(&vmf_path, &VbspCheckOptions::default()).expect("run VBSP");
    assert!(
        res.success && !res.leaked,
        "Empires starter map must compile cleanly with zero leaks; res={res:#?}"
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn compile_for_play_captures_lin_leak_and_plain_language_explanation() {
    if skip_external_python_on_wine() {
        return;
    }

    let leaking = Map::leaking_test_room().expect("leaking room");
    let tmp = TempDirGuard::new("play_leak");
    let vmf_path = tmp.dir.join("leaking_play_test.vmf");
    write_vmf(&leaking, &vmf_path).expect("write leaking VMF");

    let opts = PlayCompileOptions {
        vbsp_only: true,
        copy_to_game: false,
        ..PlayCompileOptions::default()
    };
    let res = compile_for_play(&vmf_path, &opts).expect("compile_for_play");
    assert!(!res.success, "leaking room must fail compile_for_play");
    assert!(res.leaked, "leaking room must report leaked=true");
    let leak = res.leak.as_ref().expect("leak explanation");
    assert!(
        !leak.points.is_empty(),
        "expected real VBSP .lin points; res={res:#?}"
    );
    assert!(leak.message_de.contains("rote Linie"));
    assert!(leak.message_en.contains("red line"));
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn live_empires_vpk_materials_search_and_rgba_decode() {
    if skip_local_empires_on_wine() {
        return;
    }

    let game_dir = discover_empires_game_dir()
        .expect("Empires installation must be discoverable on Linux host");
    let lib = MaterialLibrary::open_empires(&game_dir).expect("mount Empires VPKs");
    assert!(
        lib.len() > 100,
        "expected > 100 Empires materials, got {}",
        lib.len()
    );

    let queries = ["dev/", "brick", "concrete", "wood", "door"];
    let mut decoded_count = 0usize;
    let mut decoded_samples = Vec::new();

    for query in queries {
        let hits = lib.search(query, 25);
        assert!(
            !hits.is_empty(),
            "expected material search hits for `{query}`"
        );
        for mat in hits {
            if let Ok(tex) = lib.load_rgba(&mat) {
                assert!(tex.width > 0 && tex.height > 0);
                assert_eq!(tex.rgba8.len(), (tex.width * tex.height * 4) as usize);
                decoded_samples.push(format!("{} ({}x{})", tex.material, tex.width, tex.height));
                decoded_count += 1;
                break;
            }
        }
    }

    assert!(
        decoded_count >= 4,
        "expected >= 4 real VMT+VTF textures decoded, got {decoded_count} ({decoded_samples:?})"
    );
    eprintln!(
        "Empires VPK library: {} materials indexed; decoded {} real textures: {:?}",
        lib.len(),
        decoded_count,
        decoded_samples
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn live_empires_fgd_parses_core_classes_and_essential_fields() {
    if skip_local_empires_on_wine() {
        return;
    }

    let game_dir = discover_empires_game_dir()
        .expect("Empires installation must be discoverable on Linux host");
    let catalog = FgdCatalog::load_empires(&game_dir).expect("load real empires.fgd");
    assert!(
        catalog.len() > 50,
        "expected > 50 entity classes from empires.fgd, got {}",
        catalog.len()
    );

    let door = catalog.get("func_door").expect("func_door in empires.fgd");
    assert!(door.is_solid);
    for key in ["movedir", "speed", "wait", "lip"] {
        assert!(
            door.property(key).is_some(),
            "func_door missing inherited/direct property `{key}`"
        );
    }
    assert!(
        !door.spawnflags.is_empty(),
        "func_door must inherit Door spawnflags"
    );

    let light = catalog.get("light").expect("light in empires.fgd");
    assert!(!light.is_solid);
    assert!(light.property("_light").is_some());

    for class_name in [
        "func_door",
        "light",
        "light_environment",
        "env_fog_controller",
        "emp_info_params",
        "emp_imp_commander",
        "emp_info_player_imp",
    ] {
        assert!(
            catalog.get(class_name).is_some(),
            "missing `{class_name}` in real empires.fgd"
        );
        let ess = catalog.essential_fields(class_name);
        assert!(
            !ess.is_empty() && ess.len() <= MAX_ESSENTIAL_FIELDS,
            "essential fields for `{class_name}` out of range: {}",
            ess.len()
        );
    }

    let param_keys: Vec<String> = catalog
        .essential_fields("emp_info_params")
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert_eq!(
        param_keys,
        vec!["ImpReinf", "NFReinf", "ImpRes", "NFRes", "Skin"]
    );
    let spawn_keys: Vec<String> = catalog
        .essential_fields("emp_info_player_imp")
        .into_iter()
        .map(|p| p.name)
        .collect();
    assert!(spawn_keys.iter().any(|k| k == "spawnEnabled"));
    assert!(spawn_keys.iter().any(|k| k == "pointNumber"));

    eprintln!(
        "Empires FGD parsed {} placeable classes from {}",
        catalog.len(),
        game_dir.display()
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn live_empires_vpk_studiomdl_meshes_parse_commanders_buildings_and_rocks() {
    if skip_local_empires_on_wine() {
        return;
    }

    let game_dir = discover_empires_game_dir()
        .expect("Empires installation must be discoverable on Linux host");
    let models = omni_source::ModelLibrary::open_empires(&game_dir).expect("open ModelLibrary");
    let mats = MaterialLibrary::open_empires(&game_dir).expect("open MaterialLibrary");

    let samples = [
        "models/imperial/vehicles/ground/command/imp_command.mdl",
        "models/nf/vehicles/ground/command/nf_command.mdl",
        "models/imperial/buildings/barracks/imp_barracks.mdl",
        "models/nf/buildings/barracks/nf_barracks.mdl",
        "models/imperial/buildings/refinery/imp_refinery.mdl",
        "models/nf/buildings/refinery/nf_refinery.mdl",
        "models/props_wasteland/rockgranite02b.mdl",
    ];
    for path in samples {
        let mesh = models
            .load_mesh(path, 0)
            .unwrap_or_else(|e| panic!("failed to load StudioMDL `{path}`: {e}"));
        assert!(
            mesh.total_triangles() >= 32,
            "expected >= 32 tris for `{path}`, got {}",
            mesh.total_triangles()
        );
        let resolved_tex = mesh.submeshes.iter().any(|s| {
            mats.resolve_first_material(&s.material_candidates)
                .and_then(|m| mats.load_rgba(&m).ok())
                .is_some()
        });
        assert!(
            resolved_tex,
            "expected at least one decoded VTF texture for StudioMDL `{path}`"
        );
    }

    let skies = mats.list_skyboxes();
    assert!(
        skies.len() >= 10,
        "expected >= 10 complete 6-face Empires/HL2 skyboxes, got {}",
        skies.len()
    );
    for sky in ["sky_day01_01", "empsky_day1"] {
        if skies.iter().any(|s| s == sky) {
            let cube = mats
                .load_skybox_cubemap(sky)
                .unwrap_or_else(|e| panic!("load skybox `{sky}`: {e}"));
            assert!(cube.face_size >= 64 && cube.face_size <= 512);
            let want = (cube.face_size as usize) * (cube.face_size as usize) * 4;
            assert!(cube.faces_rgba8.iter().all(|f| f.len() == want));
        }
    }
}
