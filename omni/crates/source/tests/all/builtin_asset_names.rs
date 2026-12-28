//! Every material, model and sky name written into the editor must exist in the real game,
//! otherwise players see purple checkerboards or red ERROR models.

use std::fs;
use std::path::{Path, PathBuf};

use omni_source::{AtmospherePreset, MaterialLibrary, ModelLibrary, discover_empires_game_dir};

/// First folder of material names; other `a/b` strings are not materials.
const MATERIAL_ROOTS: &[&str] = &[
    "brick",
    "building_template",
    "common",
    "concrete",
    "decals",
    "detail",
    "dev",
    "glass",
    "lostcoast",
    "metal",
    "nature",
    "overlays",
    "plaster",
    "signs",
    "skybox",
    "stone",
    "tile",
    "tools",
    "wood",
];

/// Prefixes used for matching, documentation examples, and models from the game's own FGD.
const NOT_ASSETS: &[&str] = &[
    "common/nature/blend",
    "dev/dev_measure",
    "dev/reflectivity_",
    "models/nf/buildings/airfactory/nf_airfactory.mdl",
    "models/props/foo.mdl",
    "nature/blend",
    // Written into the map by the rescue itself.
    "tools/toolsinvisibledisplacement",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read source folder").flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs")
            && !path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().contains("tests"))
        {
            out.push(path);
        }
    }
}

fn is_name(s: &str) -> bool {
    s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '/' | '.'))
}

#[test]
fn builtin_asset_names_exist_in_the_game() {
    let Some(game_dir) = discover_empires_game_dir() else {
        eprintln!("skipped: Empires is not installed");
        return;
    };
    let materials = MaterialLibrary::open_empires(&game_dir).expect("mount Empires VPKs");
    let models = ModelLibrary::open_empires(&game_dir).expect("open ModelLibrary");
    assert!(materials.len() > 1000 && models.all_models().len() > 1000);

    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for krate in fs::read_dir(crates).unwrap().flatten() {
        rust_files(&krate.path().join("src"), &mut files);
    }
    let (mut checked, mut missing) = (0, Vec::new());
    for file in files {
        if file.ends_with("terrain_palette.rs") {
            continue; // Texture names, checked below.
        }
        let text = fs::read_to_string(&file).unwrap();
        let code = text.split("#[cfg(test)]").next().unwrap_or_default();
        for (i, line) in code.lines().enumerate() {
            if line.trim_start().starts_with("//") {
                continue;
            }
            for literal in line.split('"').skip(1).step_by(2) {
                let name = literal.replace("\\\\", "/").trim().to_ascii_lowercase();
                if !is_name(&name)
                    || NOT_ASSETS.contains(&name.as_str())
                    || name.contains("/mapire_")
                    || name.contains("/omni_")
                {
                    continue;
                }
                let exists = if name.starts_with("models/") && name.ends_with(".mdl") {
                    models.inspect_model(&name).is_ok()
                } else if let Some((root, rest)) = name.split_once('/')
                    && MATERIAL_ROOTS.contains(&root)
                    && !rest.is_empty()
                    && !rest.ends_with('/')
                {
                    // Fine structures are named as pictures, all others as materials.
                    let ending = if root == "detail" { "vtf" } else { "vmt" };
                    materials.has_asset(&format!("materials/{name}.{ending}"))
                } else {
                    continue;
                };
                checked += 1;
                if !exists {
                    missing.push(format!("{name} ({}:{})", file.display(), i + 1));
                }
            }
        }
    }
    for m in omni_map::TERRAIN_MATERIALS {
        for texture in [m.ground, m.cover] {
            if !materials.has_asset(&format!("materials/{texture}.vtf")) {
                missing.push(format!("{texture} ({})", m.name));
            }
        }
    }
    for preset in [
        AtmospherePreset::AlpineNoon,
        AtmospherePreset::OvercastTactical,
        AtmospherePreset::DuskAssault,
        AtmospherePreset::DesertSun,
    ] {
        let sky = preset.spec().skyname;
        for side in ["ft", "bk", "lf", "rt", "up", "dn"] {
            if !materials.has_asset(&format!("materials/skybox/{sky}{side}.vmt")) {
                missing.push(format!("sky {sky}{side}"));
            }
        }
    }
    assert!(checked > 100, "only {checked} names found");
    assert!(missing.is_empty(), "not in the game: {missing:#?}");
}
