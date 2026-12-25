//! Wave 1A tests: binary DMX `.pcf` attributes, child graphs, SpriteCard VMT hints, and VTF `0x10` sprite sheets.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use omni_source::{
    AudioVfxLibrary, MaterialLibrary, VmtRenderHints, builtin_particle_bundle,
    discover_empires_game_dir, parse_pcf_systems, parse_vmt_render_hints, parse_vtf_sprite_sheet,
};

fn empires_game_dir() -> Option<PathBuf> {
    discover_empires_game_dir().or_else(|| {
        let srv = PathBuf::from(std::env::var_os("HOME")?).join("empires-dedicated-server/empires");
        srv.join("gameinfo.txt").is_file().then_some(srv)
    })
}

enum Dv<'a> {
    Elem(i32),
    ElemArr(&'a [i32]),
    Int(i32),
    Float(f32),
    Bool(bool),
    Str(&'a str),
    Bin(&'a [u8]),
    Color([u8; 4]),
    Vec3([f32; 3]),
    Mat4,
}

fn push_idx(b: &mut Vec<u8>, ver: u32, idx: usize) {
    if ver <= 3 {
        b.extend_from_slice(&(idx as u16).to_le_bytes());
    } else {
        b.extend_from_slice(&(idx as u32).to_le_bytes());
    }
}

fn push_str(b: &mut Vec<u8>, ver: u32, s: &str, strs: &[&str]) {
    if ver <= 3 {
        b.extend_from_slice(s.as_bytes());
        b.push(0);
    } else {
        let idx = strs.iter().position(|&x| x == s).expect("str");
        b.extend_from_slice(&(idx as u32).to_le_bytes());
    }
}

fn push_val(b: &mut Vec<u8>, ver: u32, v: &Dv<'_>, strs: &[&str]) {
    match v {
        Dv::Elem(i) => {
            b.push(1);
            b.extend_from_slice(&i.to_le_bytes());
        }
        Dv::ElemArr(arr) => {
            b.push(15);
            b.extend_from_slice(&(arr.len() as u32).to_le_bytes());
            for i in *arr {
                b.extend_from_slice(&i.to_le_bytes());
            }
        }
        Dv::Int(i) => {
            b.push(2);
            b.extend_from_slice(&i.to_le_bytes());
        }
        Dv::Float(f) => {
            b.push(3);
            b.extend_from_slice(&f.to_le_bytes());
        }
        Dv::Bool(flag) => b.extend_from_slice(&[4, u8::from(*flag)]),
        Dv::Str(s) => {
            b.push(5);
            push_str(b, ver, s, strs);
        }
        Dv::Bin(raw) => {
            b.push(6);
            b.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            b.extend_from_slice(raw);
        }
        Dv::Color(c) => {
            b.push(8);
            b.extend_from_slice(c);
        }
        Dv::Vec3(v3) => {
            b.push(10);
            v3.iter()
                .for_each(|c| b.extend_from_slice(&c.to_le_bytes()));
        }
        Dv::Mat4 => {
            b.push(14);
            b.extend_from_slice(&[0u8; 64]);
        }
    }
}

type PcfElem<'a> = (&'a str, &'a str, Vec<(&'a str, Dv<'a>)>);

fn build_pcf(ver: u32, strs: &[&str], elems: &[PcfElem<'_>]) -> Vec<u8> {
    let mut b = format!("<!-- dmx encoding binary {ver} format pcf 1 -->\n\0").into_bytes();
    push_idx(&mut b, ver, strs.len());
    for s in strs {
        b.extend_from_slice(s.as_bytes());
        b.push(0);
    }
    b.extend_from_slice(&(elems.len() as u32).to_le_bytes());
    for (ty, name, _) in elems {
        push_idx(&mut b, ver, strs.iter().position(|&x| x == *ty).unwrap());
        push_str(&mut b, ver, name, strs);
        b.extend_from_slice(&[0x55u8; 16]);
    }
    for (_, _, attrs) in elems {
        b.extend_from_slice(&(attrs.len() as u32).to_le_bytes());
        for (k, v) in attrs {
            push_idx(&mut b, ver, strs.iter().position(|&x| x == *k).unwrap());
            push_val(&mut b, ver, v, strs);
        }
    }
    b
}

fn build_vtf_sheet(sheet_ver: u32, seqs: &[(u32, Vec<[f32; 4]>)]) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&sheet_ver.to_le_bytes());
    p.extend_from_slice(&(seqs.len() as u32).to_le_bytes());
    for (id, frames) in seqs {
        p.extend_from_slice(&id.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        p.extend_from_slice(&(frames.len() as f32).to_le_bytes());
        let reps = if sheet_ver == 0 { 1 } else { 4 };
        for uv in frames {
            p.extend_from_slice(&1.0f32.to_le_bytes());
            for _ in 0..reps {
                uv.iter()
                    .for_each(|c| p.extend_from_slice(&c.to_le_bytes()));
            }
        }
    }
    let mut vtf = vec![0u8; 88];
    vtf[0..4].copy_from_slice(b"VTF\0");
    vtf[4..8].copy_from_slice(&7u32.to_le_bytes());
    vtf[8..12].copy_from_slice(&3u32.to_le_bytes());
    vtf[12..16].copy_from_slice(&88u32.to_le_bytes());
    vtf[16..18].copy_from_slice(&64u16.to_le_bytes());
    vtf[18..20].copy_from_slice(&64u16.to_le_bytes());
    vtf[24..26].copy_from_slice(&1u16.to_le_bytes());
    vtf[52..56].copy_from_slice(&13i32.to_le_bytes());
    vtf[56] = 1;
    vtf[57..61].copy_from_slice(&(-1i32).to_le_bytes());
    vtf[63..65].copy_from_slice(&1u16.to_le_bytes());
    vtf[68..72].copy_from_slice(&1u32.to_le_bytes());
    vtf[80..83].copy_from_slice(&[0x10, 0x00, 0x00]);
    vtf[84..88].copy_from_slice(&88u32.to_le_bytes());
    vtf.extend_from_slice(&(p.len() as u32).to_le_bytes());
    vtf.extend_from_slice(&p);
    vtf
}

#[test]
fn parses_synthetic_pcf_v2_and_v4_full_attributes_and_fuzz_cases() {
    let (sys, op, ch) = (
        "DmeParticleSystemDefinition",
        "DmeParticleOperator",
        "DmeParticleChild",
    );
    let strs = [
        sys,
        op,
        ch,
        "material",
        "color",
        "radius",
        "max_particles",
        "initial_particles",
        "emitters",
        "initializers",
        "operators",
        "renderers",
        "children",
        "functionName",
        "emission_rate",
        "emission_duration",
        "lifetime_min",
        "lifetime_max",
        "radius_min",
        "radius_max",
        "alpha_min",
        "alpha_max",
        "sequence_min",
        "sequence_max",
        "gravity",
        "drag",
        "spin_rate_degrees",
        "animation rate",
        "animation_fit_lifetime",
        "max length",
        "child",
        "delay",
        "blob",
        "xform",
        "particle\\fire\\test.vmt",
        "particle/rain",
        "root_fx",
        "child_fx",
        "emit_continuously",
        "emit_instantaneously",
        "num_to_emit",
        "Lifetime Random",
        "Radius Random",
        "Alpha Random",
        "Sequence Random",
        "Movement Basic",
        "Radius Scale",
        "radius_start_scale",
        "radius_end_scale",
        "Rotation Spin Roll",
        "render_animated_sprites",
        "render_sprite_trail",
        "child_ref",
    ];
    for ver in [2u32, 4u32] {
        let elems = vec![
            (
                sys,
                "root_fx",
                vec![
                    ("material", Dv::Str("particle\\fire\\test.vmt")),
                    ("color", Dv::Color([255, 200, 100, 180])),
                    ("radius", Dv::Float(12.0)),
                    ("max_particles", Dv::Int(999)),
                    ("initial_particles", Dv::Int(3)),
                    ("blob", Dv::Bin(&[1, 2, 3, 4])),
                    ("xform", Dv::Mat4),
                    ("emitters", Dv::ElemArr(&[2, 3])),
                    ("initializers", Dv::ElemArr(&[4, 5, 6, 7])),
                    ("operators", Dv::ElemArr(&[8, 9, 10])),
                    ("renderers", Dv::ElemArr(&[11, 12])),
                    ("children", Dv::ElemArr(&[13])),
                ],
            ),
            (
                sys,
                "child_fx",
                vec![("material", Dv::Str("particle/rain"))],
            ),
            (
                op,
                "emit_continuously",
                vec![
                    ("functionName", Dv::Str("emit_continuously")),
                    ("emission_rate", Dv::Float(25.0)),
                    ("emission_duration", Dv::Float(2.5)),
                ],
            ),
            (
                op,
                "emit_instantaneously",
                vec![
                    ("functionName", Dv::Str("emit_instantaneously")),
                    ("num_to_emit", Dv::Int(8)),
                ],
            ),
            (
                op,
                "Lifetime Random",
                vec![
                    ("functionName", Dv::Str("Lifetime Random")),
                    ("lifetime_min", Dv::Float(1.5)),
                    ("lifetime_max", Dv::Float(3.0)),
                ],
            ),
            (
                op,
                "Radius Random",
                vec![
                    ("functionName", Dv::Str("Radius Random")),
                    ("radius_min", Dv::Float(6.0)),
                    ("radius_max", Dv::Float(18.0)),
                ],
            ),
            (
                op,
                "Alpha Random",
                vec![
                    ("functionName", Dv::Str("Alpha Random")),
                    ("alpha_min", Dv::Int(51)),
                    ("alpha_max", Dv::Int(204)),
                ],
            ),
            (
                op,
                "Sequence Random",
                vec![
                    ("functionName", Dv::Str("Sequence Random")),
                    ("sequence_min", Dv::Int(1)),
                    ("sequence_max", Dv::Int(4)),
                ],
            ),
            (
                op,
                "Movement Basic",
                vec![
                    ("functionName", Dv::Str("Movement Basic")),
                    ("gravity", Dv::Vec3([0.0, 125.0, 700.0])),
                    ("drag", Dv::Float(0.1)),
                ],
            ),
            (
                op,
                "Radius Scale",
                vec![
                    ("functionName", Dv::Str("Radius Scale")),
                    ("radius_start_scale", Dv::Float(0.5)),
                    ("radius_end_scale", Dv::Float(2.5)),
                ],
            ),
            (
                op,
                "Rotation Spin Roll",
                vec![
                    ("functionName", Dv::Str("Rotation Spin Roll")),
                    ("spin_rate_degrees", Dv::Int(45)),
                ],
            ),
            (
                op,
                "render_animated_sprites",
                vec![
                    ("functionName", Dv::Str("render_animated_sprites")),
                    ("animation rate", Dv::Float(1.5)),
                    ("animation_fit_lifetime", Dv::Bool(true)),
                ],
            ),
            (
                op,
                "render_sprite_trail",
                vec![
                    ("functionName", Dv::Str("render_sprite_trail")),
                    ("max length", Dv::Float(20.0)),
                ],
            ),
            (
                ch,
                "child_ref",
                vec![("child", Dv::Elem(1)), ("delay", Dv::Float(0.5))],
            ),
        ];
        let buf = build_pcf(ver, &strs, &elems);
        let defs = parse_pcf_systems(&buf);
        let r = defs.iter().find(|d| d.name == "root_fx").expect("root_fx");
        assert_eq!(
            (
                r.material.as_str(),
                r.max_particles,
                r.initial_particles,
                r.instant_count
            ),
            ("particle/fire/test", 512, 3, 8)
        );
        assert_eq!(
            (r.emission_rate, r.gravity, r.sequence_min, r.sequence_max),
            (25.0, [0.0, 125.0, 700.0], 1, 4)
        );
        assert!(
            r.animation_fit_lifetime
                && r.is_trail
                && r.trail_max_length == 20.0
                && (r.spin_rate_degrees - 45.0).abs() < 1e-4
        );
        assert_eq!(
            (r.children[0].name.as_str(), r.children[0].delay),
            ("child_fx", 0.5)
        );
        assert!(parse_pcf_systems(&buf[..buf.len() / 2]).len() <= defs.len());
    }
    let mut bad = build_pcf(2, &[sys, "k"], &[(sys, "s", vec![("k", Dv::Int(1))])]);
    *bad.last_mut().unwrap() = 255;
    let _ = parse_pcf_systems(&bad);
    assert!(parse_pcf_systems(b"").is_empty() && parse_pcf_systems(b"garbage").is_empty());
}

#[test]
fn spritecard_vmt_hints_and_vtf_sprite_sheet_v0_v1() {
    let h = parse_vmt_render_hints(
        "\"SpriteCard\"\n{\n $basetexture \"particle/fire\"\n $ADDSELF 1.0\n $OVERBRIGHTFACTOR 9.5\n}\n",
    );
    assert!(h.unlit && h.translucent && h.no_cull && h.additive && h.overbright == 4.0);
    assert_eq!(
        serde_json::from_str::<VmtRenderHints>(&serde_json::to_string(&h).unwrap()).unwrap(),
        h
    );

    let s0 = parse_vtf_sprite_sheet(&build_vtf_sheet(
        0,
        &[(0, vec![[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5]])],
    ))
    .unwrap();
    assert_eq!(s0.sequences[&0][1], [0.5, 0.0, 1.0, 0.5]);
    let v1 = build_vtf_sheet(1, &[(2, vec![[0.1, 0.2, 0.3, 0.4]])]);
    assert_eq!(
        parse_vtf_sprite_sheet(&v1).unwrap().sequences[&2][0],
        [0.1, 0.2, 0.3, 0.4]
    );
    let mut huge = v1.clone();
    huge[92..96].copy_from_slice(&999u32.to_le_bytes());
    assert!(
        parse_vtf_sprite_sheet(&huge).is_none()
            && parse_vtf_sprite_sheet(&v1[..v1.len() - 4]).is_none()
    );
}

#[test]
fn load_particle_bundle_resolves_cycles_and_offline_builtins() {
    for n in [
        "building_flame",
        "building_damage",
        "explosion_nuke",
        "canyon_rain",
        "glycen_snow",
        "duststorm",
        "emp_smoke_plume",
        "nf_armory_explosion",
    ] {
        assert!(builtin_particle_bundle(n).is_some(), "{n}");
    }
    assert!(builtin_particle_bundle("totally_unknown_fx").is_none());

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("omni_pcf_cycle_{stamp}"));
    fs::create_dir_all(dir.join("particles")).unwrap();
    let strs = [
        "DmeParticleSystemDefinition",
        "DmeParticleChild",
        "children",
        "child",
        "delay",
        "a",
        "b",
        "ra",
        "rb",
    ];
    let cyc = build_pcf(
        2,
        &strs,
        &[
            (
                "DmeParticleSystemDefinition",
                "a",
                vec![("children", Dv::ElemArr(&[2]))],
            ),
            (
                "DmeParticleSystemDefinition",
                "b",
                vec![("children", Dv::ElemArr(&[3]))],
            ),
            (
                "DmeParticleChild",
                "rb",
                vec![("child", Dv::Elem(1)), ("delay", Dv::Float(0.0))],
            ),
            (
                "DmeParticleChild",
                "ra",
                vec![("child", Dv::Elem(0)), ("delay", Dv::Float(0.0))],
            ),
        ],
    );
    fs::write(dir.join("particles/cycle.pcf"), cyc).unwrap();
    assert_eq!(
        AudioVfxLibrary::open_empires(&dir)
            .load_particle_bundle("a")
            .unwrap()
            .systems
            .len(),
        2
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn real_empires_buildings_nuke_and_rain_pcfs_when_installed() {
    let Some(game_dir) = empires_game_dir() else {
        return;
    };
    if let Ok(b) = fs::read(game_dir.join("particles/buildings.pcf")) {
        let defs = parse_pcf_systems(&b);
        let dmg = defs.iter().find(|d| d.name == "building_damage").unwrap();
        let ch: Vec<&str> = dmg.children.iter().map(|c| c.name.as_str()).collect();
        assert!(ch.contains(&"building_flame") && ch.contains(&"building_bloom"));
        let flame = defs.iter().find(|d| d.name == "building_flame").unwrap();
        assert!(
            flame.material.contains("fire_burning_character_depthblend")
                && flame.gravity == [0.0, 125.0, 700.0]
                && flame.emission_rate == 20.0
        );
    }
    if let Ok(n) = fs::read(game_dir.join("particles/explosion_nuke.pcf")) {
        assert_eq!(
            parse_pcf_systems(&n)
                .iter()
                .find(|d| d.name == "explosion_nuke")
                .unwrap()
                .children
                .len(),
            4
        );
    }
    if let Ok(r) = fs::read(game_dir.join("particles/canyon_rain.pcf")) {
        let rain = parse_pcf_systems(&r)
            .into_iter()
            .find(|d| d.name == "canyon_rain")
            .unwrap();
        assert!(rain.is_trail && rain.gravity[2] < 0.0);
    }
    if let Ok(mats) = MaterialLibrary::open_empires(&game_dir) {
        let fire_mat = "particle/fire_burning_character/fire_burning_character_depthblend";
        if let Ok(hints) = mats.read_vmt_hints(fire_mat) {
            assert!(hints.unlit && hints.translucent && hints.additive && hints.overbright > 1.0);
        }
        if let Some(sheet) = mats.load_sprite_sheet(fire_mat) {
            assert!(sheet.sequences.len() >= 6 && sheet.sequences[&0].len() == 12);
        }
    }
}
