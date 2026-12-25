//! Integration tests for Paket 4.3b: 3D FGD helpers, sound/soundscape scanning, and binary DMX `.pcf` parsing.

use std::fs;
use std::path::PathBuf;

use omni_source::{
    AudioVfxLibrary, FgdCatalog, FgdHelper, SoundCategory, classify_sound_category,
    discover_empires_game_dir, parse_pcf_system_names, parse_soundscape_str,
};

fn build_synthetic_pcf_v2(strings: &[&str], elements: &[(u16, &str)]) -> Vec<u8> {
    let mut buf = b"<!-- dmx encoding binary 2 format pcf 1 -->\n\0".to_vec();
    buf.extend_from_slice(&(strings.len() as u16).to_le_bytes());
    for s in strings {
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
    }
    buf.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    for (type_idx, name) in elements {
        buf.extend_from_slice(&type_idx.to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&[0xABu8; 16]);
    }
    buf
}

fn build_synthetic_pcf_v4(strings: &[&str], elements: &[(u32, u32)], crlf: bool) -> Vec<u8> {
    let mut buf = b"<!-- dmx encoding binary 4 format pcf 2 -->".to_vec();
    buf.extend_from_slice(if crlf { b"\r\n\0" } else { b"\n\0" });
    buf.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    for s in strings {
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
    }
    buf.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    for (type_idx, name_idx) in elements {
        buf.extend_from_slice(&type_idx.to_le_bytes());
        buf.extend_from_slice(&name_idx.to_le_bytes());
        buf.extend_from_slice(&[0xCDu8; 16]);
    }
    buf
}

fn empires_game_dir() -> Option<PathBuf> {
    discover_empires_game_dir().or_else(|| {
        let srv = PathBuf::from(std::env::var_os("HOME")?).join("empires-dedicated-server/empires");
        srv.join("gameinfo.txt").is_file().then_some(srv)
    })
}

fn sphere(prop: &str) -> FgdHelper {
    FgdHelper::Sphere {
        property: prop.to_owned(),
    }
}

#[test]
fn fgd_parses_all_helper_types_and_flattens_inheritance_deduped() {
    let fgd = r#"
@BaseClass sphere() origin(pivot) = BaseHelper [
    radius(float) : "Radius" : 128
    pivot(origin) : "Pivot" : ""
]
@ExtendClass sphere(radius) sidelist(sides) = child_helper [
    sides(sidelist) : "Sides" : ""
]
@PointClass base(BaseHelper) lightcone() sphere(_fifty_percent_distance) axis(hinge) cylinder(255 255 255, targetname, target, cyl_rad, targetname, targetname, cyl_rad) = child_helper : "All helpers" [
    _fifty_percent_distance(float) : "50%" : 0
    hinge(axis) : "Hinge" : ""
    cyl_rad(float) : "Cyl Radius" : 32
]
@PointClass origin() axis() sidelist() cylinder(my_radius) = DefaultsHelper : "Defaults" []
"#;
    let cat = FgdCatalog::from_fgd_str(fgd);
    let child = cat.get("child_helper").expect("child_helper");
    assert_eq!(
        child.helpers,
        vec![
            sphere("radius"),
            FgdHelper::Origin {
                property: "pivot".to_owned()
            },
            FgdHelper::LightCone,
            sphere("_fifty_percent_distance"),
            FgdHelper::Axis {
                property: "hinge".to_owned()
            },
            FgdHelper::Cylinder {
                radius_property: "cyl_rad".to_owned()
            },
            FgdHelper::SideList {
                property: "sides".to_owned()
            },
        ]
    );
    let json = serde_json::to_string(&child.helpers[0]).expect("serialize helper");
    assert!(json.contains("\"kind\":\"sphere\"") && json.contains("\"property\":\"radius\""));

    let defaults = cat.get("DefaultsHelper").expect("DefaultsHelper");
    assert_eq!(
        defaults.helpers,
        vec![
            FgdHelper::Origin {
                property: "origin".to_owned()
            },
            FgdHelper::Axis {
                property: "axis".to_owned()
            },
            FgdHelper::SideList {
                property: "sides".to_owned()
            },
            FgdHelper::Cylinder {
                radius_property: "my_radius".to_owned()
            },
        ]
    );
}

#[test]
fn builtin_fallback_fgd_has_required_helpers_and_classes() {
    let cat = FgdCatalog::builtin_fallback();
    assert_eq!(
        cat.get("light").unwrap().helpers,
        vec![
            sphere("_fifty_percent_distance"),
            sphere("_zero_percent_distance")
        ]
    );
    let spot = cat.get("light_spot").unwrap();
    assert!(spot.helpers.contains(&FgdHelper::LightCone));
    assert!(spot.helpers.contains(&sphere("_fifty_percent_distance")));
    assert!(spot.helpers.contains(&sphere("_zero_percent_distance")));
    assert_eq!(
        cat.get("light_dynamic").unwrap().helpers,
        vec![sphere("distance"), FgdHelper::LightCone]
    );
    assert_eq!(
        cat.get("prop_static").unwrap().helpers,
        vec![sphere("fademindist"), sphere("fademaxdist")]
    );

    let ambient = cat.get("ambient_generic").expect("ambient_generic");
    assert_eq!(ambient.helpers, vec![sphere("radius")]);
    for key in ["message", "radius", "health", "pitch"] {
        assert!(ambient.property(key).is_some(), "ambient_generic.{key}");
    }
    let soundscape = cat.get("env_soundscape").expect("env_soundscape");
    assert_eq!(soundscape.helpers, vec![sphere("radius")]);
    for key in ["soundscape", "radius", "StartDisabled"] {
        assert!(soundscape.property(key).is_some(), "env_soundscape.{key}");
    }
    let cubemap = cat.get("env_cubemap").expect("env_cubemap");
    assert_eq!(
        cubemap.helpers,
        vec![FgdHelper::SideList {
            property: "sides".to_owned()
        }]
    );
    for key in ["sides", "cubemapsize"] {
        assert!(cubemap.property(key).is_some(), "env_cubemap.{key}");
    }
    let door_rot = cat.get("func_door_rotating").expect("func_door_rotating");
    assert!(door_rot.is_solid);
    assert_eq!(
        door_rot.helpers,
        vec![
            FgdHelper::Origin {
                property: "origin".to_owned()
            },
            FgdHelper::Axis {
                property: "axis".to_owned()
            },
        ]
    );
    let pfx = cat
        .get("info_particle_system")
        .expect("info_particle_system");
    for key in ["effect_name", "start_active", "angles", "cpoint1"] {
        assert!(pfx.property(key).is_some(), "info_particle_system.{key}");
    }
    assert_eq!(pfx.property("start_active").unwrap().choices.len(), 2);
}

#[test]
fn parses_synthetic_pcf_v2_v4_and_rejects_malformed_bytes() {
    let v2 = build_synthetic_pcf_v2(
        &["DmElement", "DmeParticleSystemDefinition"],
        &[
            (0, "ignored_root"),
            (1, "emp_spark"),
            (1, "emp_flame"),
            (1, "emp_spark"),
            (1, ""),
        ],
    );
    assert_eq!(parse_pcf_system_names(&v2), vec!["emp_flame", "emp_spark"]);

    let v4 = build_synthetic_pcf_v4(
        &[
            "DmElement",
            "DmeParticleSystemDefinition",
            "nuke_plume",
            "nuke_core",
            "root",
        ],
        &[(0, 4), (1, 2), (1, 3), (1, 2), (99, 2)],
        true,
    );
    assert_eq!(parse_pcf_system_names(&v4), vec!["nuke_core", "nuke_plume"]);

    for bad in [
        &b""[..],
        &b"not a pcf"[..],
        &b"<!-- dmx encoding binary 9 format pcf 1 -->\n\0"[..],
        &b"<!-- dmx encoding binary 2 format pcf 1 -->\n\0\xff\xff"[..],
        &v2[..v2.len() - 4],
        &v4[..25],
    ] {
        assert!(parse_pcf_system_names(bad).is_empty());
    }
}

#[test]
fn parses_soundscapes_classifies_categories_and_covers_builtin_fallback() {
    let cases = [
        (
            "ambient/buildings/refinery/ambience.wav",
            SoundCategory::Buildings,
        ),
        (
            "ambient/atmosphere/weather/thunder1.wav",
            SoundCategory::Nature,
        ),
        (
            "ambient/atmosphere/ambient battle.wav",
            SoundCategory::Ambient,
        ),
        ("vehicles/afv/afv_idle_loop.wav", SoundCategory::Vehicles),
        ("weapons/155mm_howitzer_whistle.wav", SoundCategory::Combat),
        ("explosion/grenade2.wav", SoundCategory::Combat),
        ("vo/commander/armory.wav", SoundCategory::UiVoice),
        (
            "physics/metal/metal_box_impact_hard1.wav",
            SoundCategory::Other,
        ),
    ];
    for (path, expected) in cases {
        assert_eq!(classify_sound_category(path), expected, "{path}");
    }

    let kv = r#"
// Header comment
"soundscapes_manifest" { "file" "scripts/soundscapes.txt" }
"emp.test_bunker"
{
    "dsp" "18" // concrete medium
    "playlooping" { "volume" "0.6" "wave" "ambient\machines\hum.wav" }
    "playrandom" { "rndwave" { "wave" "ambient/materials/metal_stress2.wav" } }
}
"emp.outdoor_wind"
{
    "playrandom" { "rndwave" { "wave" "*ambient/wind/wind_hit1.wav" } }
}
"#;
    let parsed = parse_soundscape_str(kv, "scripts/soundscapes_test.txt");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].name, "emp.test_bunker");
    assert_eq!(parsed[0].dsp, Some(18));
    assert_eq!(
        parsed[0].sample_wave.as_deref(),
        Some("ambient/machines/hum.wav")
    );
    assert_eq!(parsed[1].name, "emp.outdoor_wind");
    assert_eq!(parsed[1].dsp, None);
    assert_eq!(
        parsed[1].sample_wave.as_deref(),
        Some("ambient/wind/wind_hit1.wav")
    );

    let fb = AudioVfxLibrary::builtin_fallback();
    assert!(!fb.is_live());
    assert!(!fb.sounds().is_empty() && !fb.soundscapes().is_empty() && !fb.particles().is_empty());
    assert!(
        !fb.search_sounds("refinery", Some(SoundCategory::Buildings), 10)
            .is_empty()
    );
    assert!(!fb.search_soundscapes("canyon", 10).is_empty());
    assert!(!fb.search_particles("nuke", 10).is_empty());
}

#[test]
fn real_empires_fgd_pcf_and_audio_vfx_library_when_installed() {
    let Some(game_dir) = empires_game_dir() else {
        return;
    };
    if let Ok(cat) = FgdCatalog::load_empires(&game_dir) {
        if let Some(spot) = cat.get("light_spot") {
            assert!(spot.helpers.contains(&FgdHelper::LightCone));
        }
        if let Some(cubemap) = cat.get("env_cubemap") {
            assert!(cubemap.helpers.contains(&FgdHelper::SideList {
                property: "sides".to_owned()
            }));
        }
        if let Some(light) = cat.get("light") {
            assert!(light.helpers.contains(&sphere("_fifty_percent_distance")));
        }
        if let Some(path_track) = cat.get("path_track") {
            assert!(
                path_track
                    .helpers
                    .iter()
                    .any(|h| matches!(h, FgdHelper::Cylinder { .. }))
            );
        }
    }
    let buildings_pcf = game_dir.join("particles/buildings.pcf");
    if buildings_pcf.is_file() {
        let names = parse_pcf_system_names(&fs::read(&buildings_pcf).expect("read buildings.pcf"));
        assert!(names.iter().any(|n| n == "building_damage"));
        assert!(names.iter().any(|n| n == "building_flame"));
    }
    let nuke_pcf = game_dir.join("particles/explosion_nuke.pcf");
    if nuke_pcf.is_file() {
        let names = parse_pcf_system_names(&fs::read(&nuke_pcf).expect("read explosion_nuke.pcf"));
        assert!(names.iter().any(|n| n == "explosion_nuke"));
        assert!(names.iter().any(|n| n == "nuke_explode"));
    }
    let lib = AudioVfxLibrary::open_empires(&game_dir);
    assert!(lib.is_live() && lib.sounds().len() > 50);
    assert!(!lib.soundscapes().is_empty() && !lib.particles().is_empty());
}

#[test]
fn pcf_v4_does_not_amplify_clones_for_non_particle_or_duplicate_elements() {
    // 1 huge string referenced by 4,000 non-particle elements + 500 duplicate particle elements.
    let mut bytes = b"<!-- dmx encoding binary 4 format pcf 1 -->\n\0".to_vec();
    let huge = "X".repeat(8192);
    let strings = [
        "DmeParticleSystemDefinition",
        "OtherType",
        &huge,
        "smoke_ok",
    ];
    bytes.extend_from_slice(&(strings.len() as u32).to_le_bytes());
    for s in strings {
        bytes.extend_from_slice(s.as_bytes());
        bytes.push(0);
    }
    let total_elems: u32 = 4_500;
    bytes.extend_from_slice(&total_elems.to_le_bytes());
    for i in 0..total_elems {
        let (t_idx, n_idx) = if i < 4_000 {
            (1u32, 2u32)
        } else {
            (0u32, 3u32)
        };
        bytes.extend_from_slice(&t_idx.to_le_bytes());
        bytes.extend_from_slice(&n_idx.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 16]);
    }
    let names = parse_pcf_system_names(&bytes);
    assert_eq!(names, vec!["smoke_ok".to_owned()]);
}
