//! A map must carry every ambient soundscape, weather picture and own particle effect it uses.

use std::fs;
use std::path::{Path, PathBuf};

use omni_source::{
    AutoPakReport, AutoPakRequest, BSP_LUMP_COUNT, BSP_MAGIC, LUMP_ENTITIES, auto_pack_bsp,
    parse_soundscape_str, read_bsp_pakfile_entries,
};

fn bsp_with_entities(entities: &str) -> Vec<u8> {
    let text = format!("{entities}\0").into_bytes();
    let mut out = vec![0u8; 8 + BSP_LUMP_COUNT * 16 + 4];
    out[0..4].copy_from_slice(BSP_MAGIC);
    out[4..8].copy_from_slice(&20u32.to_le_bytes());
    let (offset, length) = (out.len() as u32, text.len() as u32);
    let entry = 8 + LUMP_ENTITIES * 16;
    out[entry..entry + 4].copy_from_slice(&offset.to_le_bytes());
    out[entry + 4..entry + 8].copy_from_slice(&length.to_le_bytes());
    out.extend_from_slice(&text);
    out
}

fn soundscapes(names: &[&str]) -> String {
    let mut out = String::from("{\n\"classname\" \"worldspawn\"\n}\n");
    for name in names {
        out += &format!("{{\n\"classname\" \"env_soundscape\"\n\"soundscape\" \"{name}\"\n}}\n");
    }
    out
}

/// Packs a map with the given soundscapes; `own` is the project's own sound file.
fn pack(label: &str, names: &[&str], own: Option<&str>) -> (AutoPakReport, Option<String>) {
    let tmp: PathBuf =
        std::env::temp_dir().join(format!("omni_soundscape_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let write = |root: &Path, rel: &str, data: &[u8]| {
        let path = root.join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, data).unwrap();
    };
    write(&tmp, "game/gameinfo.txt", b"");
    write(&tmp, "assets/sound/mymap/hum.wav", b"RIFF");
    if let Some(text) = own {
        write(
            &tmp,
            "assets/scripts/soundscapes_mymap.txt",
            text.as_bytes(),
        );
    }
    let bsp_path = tmp.join("MyMap.bsp");
    fs::write(&bsp_path, bsp_with_entities(&soundscapes(names))).unwrap();
    let request = AutoPakRequest {
        bsp_path: bsp_path.clone(),
        game_dir: tmp.join("game"),
        search_roots: vec![tmp.join("assets")],
        map_name: None,
    };
    let report = auto_pack_bsp(&request).unwrap();
    let packed = fs::read(&bsp_path).unwrap();
    let file = read_bsp_pakfile_entries(&packed)
        .unwrap()
        .remove("scripts/soundscapes_mymap.txt");
    // A second run finds everything in place.
    assert!(auto_pack_bsp(&request).unwrap().packed.is_empty());
    let _ = fs::remove_dir_all(&tmp);
    (report, file.map(|b| String::from_utf8(b).unwrap()))
}

fn names(text: &str) -> Vec<String> {
    parse_soundscape_str(text, "")
        .into_iter()
        .map(|s| s.name)
        .collect()
}

#[test]
fn used_builtin_soundscapes_are_packed_and_unused_ones_are_not() {
    let (_, file) = pack("builtin", &["Mapire_Snow", "emp_bunker_interior"], None);
    let mut found = names(&file.expect("sound file"));
    found.sort();
    assert_eq!(found, ["emp_bunker_interior", "mapire_snow"]);

    let (report, file) = pack("none", &["some_game_soundscape"], None);
    assert!(file.is_none() && report.packed.is_empty());
}

#[test]
fn own_sound_file_wins_and_brings_its_sounds() {
    let own = "\"mymap.hall\"\n{\n\"playlooping\"\n{\n\"wave\" \"*mymap/hum.wav\"\n}\n}\n\
               \"mapire_snow\"\n{\n\"dsp\" \"3\"\n}";
    let used = ["mymap.hall", "mapire_snow", "mapire_cave"];
    let (report, file) = pack("own", &used, Some(own));
    let file = file.expect("sound file");
    assert_eq!(names(&file), ["mymap.hall", "mapire_snow", "mapire_cave"]);
    assert!(file.starts_with(own), "own text must stay untouched");
    assert!(report.packed.contains(&"sound/mymap/hum.wav".to_owned()));
}

#[test]
fn own_snow_flakes_travel_only_with_maps_that_have_weather() {
    let tmp: PathBuf = std::env::temp_dir().join(format!("omni_flakes_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let effects = tmp.join("assets/materials/effects");
    fs::create_dir_all(&effects).unwrap();
    fs::create_dir_all(tmp.join("game")).unwrap();
    fs::write(tmp.join("game/gameinfo.txt"), b"").unwrap();
    fs::write(
        effects.join("fleck_ash1.vmt"),
        b"\"UnlitGeneric\"\n{\n\"$basetexture\" \"effects/fleck_ash1\"\n}\n",
    )
    .unwrap();
    fs::write(effects.join("fleck_ash1.vtf"), b"VTF").unwrap();
    let packed = |class: &str| {
        let bsp_path = tmp.join(format!("{class}.bsp"));
        let entities =
            format!("{{\n\"classname\" \"worldspawn\"\n}}\n{{\n\"classname\" \"{class}\"\n}}\n");
        fs::write(&bsp_path, bsp_with_entities(&entities)).unwrap();
        let request = AutoPakRequest {
            bsp_path,
            game_dir: tmp.join("game"),
            search_roots: vec![tmp.join("assets")],
            map_name: None,
        };
        let mut report = auto_pack_bsp(&request).unwrap();
        assert!(report.missing.is_empty(), "{:?}", report.missing);
        report.packed.sort();
        report.packed
    };
    let files = packed("func_precipitation");
    for name in [
        "fleck_ash1",
        "fleck_ash2",
        "fleck_ash3",
        "ember_swirling001",
    ] {
        for ext in ["vmt", "vtf"] {
            let file = format!("materials/effects/{name}.{ext}");
            assert!(files.contains(&file), "{file} would be a pink square");
        }
    }
    let bsp = fs::read(tmp.join("func_precipitation.bsp")).unwrap();
    let entries = read_bsp_pakfile_entries(&bsp).unwrap();
    assert_eq!(entries["materials/effects/fleck_ash1.vtf"], b"VTF", "own");
    assert!(entries["materials/effects/fleck_ash2.vtf"].len() > 1024);
    assert!(packed("func_brush").is_empty());
    let _ = fs::remove_dir_all(&tmp);
}

/// One effect file with a single system that draws `effects/my_flake`.
fn one_effect() -> Vec<u8> {
    let words = [
        "DmElement",
        "particleSystemDefinitions",
        "DmeParticleSystemDefinition",
        "material",
    ];
    let mut b = b"<!-- dmx encoding binary 2 format pcf 1 -->\n\0".to_vec();
    b.extend_from_slice(&(words.len() as u16).to_le_bytes());
    for word in words {
        b.extend_from_slice(word.as_bytes());
        b.push(0);
    }
    b.extend_from_slice(&2u32.to_le_bytes());
    for (word, name) in [(0u16, "root"), (2, "my_snow")] {
        b.extend_from_slice(&word.to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.push(0);
        b.extend_from_slice(&[0x55; 16]);
    }
    // Root: one list entry that points at the system. System: its material.
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&[1, 0, 15, 1, 0, 0, 0, 1, 0, 0, 0]);
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&[3, 0, 5]);
    b.extend_from_slice(b"effects\\my_flake.vmt\0");
    b
}

/// Names of the files a map takes along when the project holds `files`.
fn packed_with(map: &str, files: &[(&str, &[u8])]) -> Vec<String> {
    let tmp: PathBuf = std::env::temp_dir().join(format!("omni_own_{map}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("game")).unwrap();
    fs::write(tmp.join("game/gameinfo.txt"), b"").unwrap();
    for (rel, data) in files {
        let path = tmp.join("assets").join(rel);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, data).unwrap();
    }
    let bsp_path = tmp.join(format!("{map}.bsp"));
    let world = bsp_with_entities("{\n\"classname\" \"worldspawn\"\n}\n");
    fs::write(&bsp_path, world).unwrap();
    let report = auto_pack_bsp(&AutoPakRequest {
        bsp_path,
        game_dir: tmp.join("game"),
        search_roots: vec![tmp.join("assets")],
        map_name: None,
    })
    .unwrap();
    assert!(report.missing.is_empty(), "{:?}", report.missing);
    let _ = fs::remove_dir_all(&tmp);
    report.packed
}

#[test]
fn own_particle_effects_travel_with_the_map_and_its_pictures() {
    let effect = one_effect();
    let files: [(&str, &[u8]); 4] = [
        (
            "maps/snowmap_particles.txt",
            b"particles_manifest\n{\n\"file\" \"!particles/snowmap.pcf\"\n}\n",
        ),
        ("particles/snowmap.pcf", &effect),
        (
            "materials/effects/my_flake.vmt",
            b"\"UnlitGeneric\"\n{\n\"$basetexture\" \"effects/my_flake\"\n}\n",
        ),
        ("materials/effects/my_flake.vtf", b"VTF"),
    ];
    assert_eq!(
        packed_with("snowmap", &files),
        [
            "maps/snowmap_particles.txt",
            "materials/effects/my_flake.vmt",
            "materials/effects/my_flake.vtf",
            "particles/snowmap.pcf",
        ]
    );
    assert!(packed_with("plainmap", &files).is_empty());
}

#[test]
fn replaced_game_sounds_travel_with_the_map() {
    let files: [(&str, &[u8]); 3] = [
        (
            "maps/divemap_level_sounds.txt",
            b"\"Player.AmbientUnderWater\"\n{\n\"rndwave\"\n{\n\"wave\" \"#divemap/deep.wav\"\n}\n}\n",
        ),
        ("sound/divemap/deep.wav", b"RIFF"),
        ("sound/divemap/unused.wav", b"RIFF"),
    ];
    assert_eq!(
        packed_with("divemap", &files),
        ["maps/divemap_level_sounds.txt", "sound/divemap/deep.wav"]
    );
    assert!(packed_with("drymap", &files).is_empty());
}
