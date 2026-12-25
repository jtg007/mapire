//! Integration tests for Paket 5.1b (`WorldVertexTransition` blending + `I8`/`A8`/`IA88` VTF decoding).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_source::{
    FORMAT_A8, FORMAT_I8, FORMAT_IA88, MaterialLibrary, VmtRenderHints, decode_vtf_rgba8,
    discover_empires_game_dir, dxt::FORMAT_RGBA8888, parse_vmt_render_hints,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("omni_51b_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }

    fn write(&self, rel: &str, bytes: &[u8]) {
        let full = self.dir.join(rel);
        fs::create_dir_all(full.parent().expect("parent")).expect("mkdir");
        fs::write(&full, bytes).expect("write");
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn build_vtf_72(width: u16, height: u16, format: i32, payload: &[u8]) -> Vec<u8> {
    let mut vtf = vec![0u8; 64 + payload.len()];
    vtf[0..4].copy_from_slice(b"VTF\0");
    vtf[4..8].copy_from_slice(&7u32.to_le_bytes());
    vtf[8..12].copy_from_slice(&2u32.to_le_bytes());
    vtf[12..16].copy_from_slice(&64u32.to_le_bytes());
    vtf[16..18].copy_from_slice(&width.to_le_bytes());
    vtf[18..20].copy_from_slice(&height.to_le_bytes());
    vtf[24..26].copy_from_slice(&1u16.to_le_bytes());
    vtf[52..56].copy_from_slice(&format.to_le_bytes());
    vtf[56] = 1;
    vtf[57..61].copy_from_slice(&(-1i32).to_le_bytes());
    vtf[63..65].copy_from_slice(&1u16.to_le_bytes());
    vtf[64..].copy_from_slice(payload);
    vtf
}

fn build_vtf_74(width: u16, height: u16, format: i32, payload: &[u8]) -> Vec<u8> {
    let mut vtf = vec![0u8; 88 + payload.len()];
    vtf[0..4].copy_from_slice(b"VTF\0");
    vtf[4..8].copy_from_slice(&7u32.to_le_bytes());
    vtf[8..12].copy_from_slice(&4u32.to_le_bytes());
    vtf[12..16].copy_from_slice(&88u32.to_le_bytes());
    vtf[16..18].copy_from_slice(&width.to_le_bytes());
    vtf[18..20].copy_from_slice(&height.to_le_bytes());
    vtf[24..26].copy_from_slice(&1u16.to_le_bytes());
    vtf[52..56].copy_from_slice(&format.to_le_bytes());
    vtf[56] = 1;
    vtf[57..61].copy_from_slice(&(-1i32).to_le_bytes());
    vtf[63..65].copy_from_slice(&1u16.to_le_bytes());
    vtf[68..72].copy_from_slice(&1u32.to_le_bytes());
    vtf[80..83].copy_from_slice(&[0x30, 0x00, 0x00]);
    vtf[84..88].copy_from_slice(&88u32.to_le_bytes());
    vtf[88..].copy_from_slice(payload);
    vtf
}

#[test]
fn decodes_synthetic_vtf_72_and_74_i8_a8_and_ia88() {
    let img_i8 = decode_vtf_rgba8(&build_vtf_72(2, 1, FORMAT_I8, &[32, 224])).expect("vtf72 i8");
    assert_eq!(
        (img_i8.width, img_i8.height, img_i8.format),
        (2, 1, FORMAT_I8)
    );
    assert_eq!(img_i8.rgba8, vec![32, 32, 32, 255, 224, 224, 224, 255]);

    let img_a8 = decode_vtf_rgba8(&build_vtf_74(2, 1, FORMAT_A8, &[64, 192])).expect("vtf74 a8");
    assert_eq!(
        (img_a8.width, img_a8.height, img_a8.format),
        (2, 1, FORMAT_A8)
    );
    assert_eq!(img_a8.rgba8, vec![64, 64, 64, 64, 192, 192, 192, 192]);

    let img_ia88 = decode_vtf_rgba8(&build_vtf_74(2, 1, FORMAT_IA88, &[10, 200, 90, 255]))
        .expect("vtf74 ia88");
    assert_eq!(img_ia88.rgba8, vec![10, 10, 10, 200, 90, 90, 90, 255]);
}

#[test]
fn loads_wvt_blend_material_patch_inheritance_and_degrades_optional_slots() {
    let tmp = TempDirGuard::new("wvt_mat");
    tmp.write(
        "materials/terrain/grass.vtf",
        &build_vtf_72(1, 1, FORMAT_RGBA8888, &[30, 160, 40, 255]),
    );
    tmp.write(
        "materials/terrain/rock.vtf",
        &build_vtf_72(1, 1, FORMAT_RGBA8888, &[120, 115, 110, 255]),
    );
    tmp.write(
        "materials/terrain/mask_i8.vtf",
        &build_vtf_72(2, 1, FORMAT_I8, &[50, 210]),
    );
    tmp.write(
        "materials/terrain/mask_a8.vtf",
        &build_vtf_74(2, 1, FORMAT_A8, &[80, 240]),
    );
    tmp.write("materials/terrain/corrupt.vtf", b"NOT_A_VALID_VTF");

    let base_vmt = r#"
"WorldVertexTransition"
{
    "$basetexture" "terrain/grass"
    "$basetexture2" "terrain/rock"
    "$blendmodulatetexture" "terrain/mask_i8"
    "$basetexturetransform" "center .5 .5 scale 2 2 rotate 0 translate 0.25 0"
    "$basetexturetransform2" "scale 0.5 0.5 translate -0.1 0.2"
    "$blendmasktransform" "center .5 .5 scale 4 4 rotate 0 translate 0.125 0.5"
}
"#;
    tmp.write("materials/terrain/blend_base.vmt", base_vmt.as_bytes());
    tmp.write(
        "materials/terrain/blend_patch_a8.vmt",
        r#"
"Patch"
{
    include "materials/terrain/blend_base.vmt"
    "replace"
    {
        "$blendmodulatetexture" "terrain/mask_a8"
        "$blendmodulatetexturetransform" "scale 3 1.5 translate 0.5 -0.25"
    }
}
"#
        .as_bytes(),
    );
    tmp.write(
        "materials/terrain/blend_partial.vmt",
        r#"
"WorldVertexTransition"
{
    "$basetexture" "terrain/grass"
    "$basetexture2" "terrain/does_not_exist"
    "$blendmodulatetexture" "terrain/corrupt"
}
"#
        .as_bytes(),
    );

    let lib = MaterialLibrary::from_sources(vec![tmp.dir.clone()], Vec::new());

    let hints = lib.read_vmt_hints("terrain/blend_base").expect("hints");
    assert!(hints.is_world_vertex_transition);
    assert_eq!(
        hints.blendmodulatetexture.as_deref(),
        Some("terrain/mask_i8")
    );
    assert_eq!(hints.basetexture_transform, [2.0, 2.0, 0.25, 0.0]);
    assert_eq!(hints.basetexture2_transform, [0.5, 0.5, -0.1, 0.2]);
    assert_eq!(hints.blend_mask_transform, [4.0, 4.0, 0.125, 0.5]);

    // Serde backward compatibility for old JSON lacking the new Paket 5.1b fields.
    let legacy_json = r#"{"basetexture":"brick/a","basetexture2":null,"alpha_test":false,"translucent":false,"no_cull":false,"unlit":false,"tint_rgb":[1.0,1.0,1.0]}"#;
    let legacy: VmtRenderHints = serde_json::from_str(legacy_json).expect("legacy json");
    assert!(!legacy.is_world_vertex_transition);
    assert_eq!(legacy.blendmodulatetexture, None);
    assert_eq!(legacy.basetexture_transform, [1.0, 1.0, 0.0, 0.0]);
    assert_eq!(legacy.basetexture2_transform, [1.0, 1.0, 0.0, 0.0]);
    assert_eq!(legacy.blend_mask_transform, [1.0, 1.0, 0.0, 0.0]);

    let blend_i8 = lib
        .load_blend_material("terrain/blend_base")
        .expect("blend i8");
    assert_eq!(blend_i8.base.rgba8, vec![30, 160, 40, 255]);
    assert_eq!(
        blend_i8.base2.as_ref().expect("base2").rgba8,
        vec![120, 115, 110, 255]
    );
    assert_eq!(
        blend_i8.blend_modulate.as_ref().expect("mask i8").rgba8,
        vec![50, 50, 50, 255, 210, 210, 210, 255]
    );

    let patched = lib
        .load_blend_material("terrain/blend_patch_a8")
        .expect("patched blend");
    assert_eq!(patched.base_transform, [2.0, 2.0, 0.25, 0.0]);
    assert_eq!(patched.base2_transform, [0.5, 0.5, -0.1, 0.2]);
    assert_eq!(patched.blend_mask_transform, [3.0, 1.5, 0.5, -0.25]);
    assert_eq!(
        patched.base2.as_ref().expect("inherited base2").rgba8,
        vec![120, 115, 110, 255]
    );
    assert_eq!(
        patched.blend_modulate.as_ref().expect("mask a8").rgba8,
        vec![80, 80, 80, 80, 240, 240, 240, 240]
    );

    // LightmappedGeneric with both basetexture and basetexture2 is treated as WVT.
    let dual = parse_vmt_render_hints(
        "\"LightmappedGeneric\"\n{\n    \"$basetexture\" \"a\"\n    \"$basetexture2\" \"b\"\n}",
    );
    assert!(dual.is_world_vertex_transition);

    // Missing/corrupt optional slots degrade to None instead of failing the material.
    let partial = lib
        .load_blend_material("terrain/blend_partial")
        .expect("partial");
    assert_eq!(partial.base.rgba8, vec![30, 160, 40, 255]);
    assert!(partial.base2.is_none());
    assert!(partial.blend_modulate.is_none());
}

#[test]
fn live_empires_vpk_world_vertex_transition_materials_load_cleanly() {
    let Some(game_dir) = discover_empires_game_dir() else {
        eprintln!("skipping live Empires WVT scan: Empires not installed on host");
        return;
    };
    let lib = MaterialLibrary::open_empires(&game_dir).expect("open Empires VPKs");
    let mut wvt_found = 0usize;
    let mut base2_decoded = 0usize;
    let mut mask_decoded = 0usize;
    let mut samples = Vec::new();

    for mat in lib.all_materials() {
        let Ok(hints) = lib.read_vmt_hints(mat) else {
            continue;
        };
        if !hints.is_world_vertex_transition {
            continue;
        }
        wvt_found += 1;
        if let Ok(blend) = lib.load_blend_material(mat) {
            assert!(blend.base.width > 0 && blend.base.height > 0);
            if let Some(ref b2) = blend.base2 {
                assert!(b2.width > 0 && b2.height > 0);
                base2_decoded += 1;
            }
            if let Some(ref m) = blend.blend_modulate {
                assert!(m.width > 0 && m.height > 0);
                mask_decoded += 1;
            }
            if samples.len() < 5 && (blend.blend_modulate.is_some() || blend.base2.is_some()) {
                samples.push(format!(
                    "{mat} (base2={}, mask={})",
                    blend.base2.is_some(),
                    blend.blend_modulate.is_some()
                ));
            }
            if wvt_found >= 40 && base2_decoded >= 5 && mask_decoded >= 1 {
                break;
            }
        }
    }

    assert!(
        wvt_found > 0,
        "expected at least one WorldVertexTransition material in Empires"
    );
    assert!(
        base2_decoded > 0,
        "expected at least one decoded $basetexture2 in Empires (found {wvt_found} WVT)"
    );
    eprintln!(
        "Empires WVT scan: wvt={wvt_found}, base2_decoded={base2_decoded}, mask_decoded={mask_decoded}, samples={samples:?}"
    );
}
