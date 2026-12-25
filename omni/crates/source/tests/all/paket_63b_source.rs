//! Paket 6.3b pure-Rust `omni-source` tests: HDR VTF 7.2, panorama skybox conversion &
//! sun extraction, `MaterialLibrary` custom skybox / `$hdrbasetexture`, `detail_omni.vbsp`,
//! `detailsprites_v2`, `skyboxfade`, `cloud_abyss_sea`, `omni_foliage.rad`, AutoPak, `-lights`,
//! and Auto-Cubemap planning & Lump-40 inspection.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity, Map};
use omni_source::{
    AutoPakRequest, BSP_LUMP_COUNT, BSP_MAGIC, COMBINED_DETAIL_MATERIAL, CompilerRuntime,
    CompilerToolchain, CubemapBakeMode, CustomCompileFlags, DETAIL_SPRITE_SAFE_BUDGET,
    DETAIL_VBSP_FILENAME, FORMAT_BGRA8888, FORMAT_RGBA16161616F, LUMP_ENTITIES, MaterialLibrary,
    NativeCompileProfile, PanoramaConvertOptions, PanoramaVtfFormat, SKYBOX_CUBE_SUFFIXES,
    SKYBOX_TREES_DETAIL_TYPE, auto_pack_bsp, build_compile_steps_with_lights,
    build_detail_vbsp_text, build_foliage_rad_text, cloud_abyss_sea_vmt_text,
    convert_panorama_to_skybox, decode_vtf_rgba8, encode_vtf_72_bgra8888_mipmapped,
    estimate_and_clamp_detail_budget, extract_panorama_atmosphere, f16_to_f32, f32_to_f16,
    generate_skybox_fade_vtf, inspect_bsp_packed_cubemaps, load_panorama_bytes,
    pack_files_into_bsp_bytes, parse_vtf_header, plan_cubemap_bake, skybox_fade_vmt_text,
    skybox_forest_vmt_text, write_foliage_rad, write_paket_63b_world_assets,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("omni_p63b_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn encode_rgbe(r: f32, g: f32, b: f32) -> [u8; 4] {
    let peak = r.max(g).max(b);
    if peak < 1e-32 {
        return [0, 0, 0, 0];
    }
    let exp = peak.log2().floor() as i32 + 1;
    let scale = 2.0f32.powi(-exp) * 255.999;
    let e = (exp + 128).clamp(0, 255) as u8;
    [
        (r * scale).clamp(0.0, 255.0) as u8,
        (g * scale).clamp(0.0, 255.0) as u8,
        (b * scale).clamp(0.0, 255.0) as u8,
        e,
    ]
}

fn build_synthetic_rle_hdr(w: usize, h: usize, sun_x: usize, sun_y: usize) -> Vec<u8> {
    let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
    let mut row = vec![[0u8; 4]; w];
    for y in 0..h {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, px) in row.iter_mut().enumerate() {
            let dx = x as f32 - sun_x as f32;
            let dy = y as f32 - sun_y as f32;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= 2.2 {
                *px = encode_rgbe(24.0, 20.0, 14.0);
            } else if v < 0.55 {
                let sky_t = (1.0 - v / 0.55).clamp(0.0, 1.0);
                *px = encode_rgbe(
                    0.35 + 0.15 * (1.0 - sky_t),
                    0.50 + 0.15 * sky_t,
                    0.75 + 0.35 * sky_t,
                );
            } else {
                *px = encode_rgbe(0.18, 0.16, 0.12);
            }
        }
        // New-style Radiance adaptive RLE header for scanline width `w`.
        out.extend_from_slice(&[2, 2, (w >> 8) as u8, (w & 0xFF) as u8]);
        for ch in 0..4usize {
            let chan: Vec<u8> = row.iter().map(|px| px[ch]).collect();
            let mut x = 0usize;
            while x < w {
                let mut run = 1usize;
                while x + run < w && run < 127 && chan[x + run] == chan[x] {
                    run += 1;
                }
                if run >= 4 {
                    out.extend_from_slice(&[128 + run as u8, chan[x]]);
                    x += run;
                } else {
                    let mut lit = 1usize;
                    while x + lit < w && lit < 128 && chan[x + lit] != chan[x + lit - 1] {
                        lit += 1;
                    }
                    out.push(lit as u8);
                    out.extend_from_slice(&chan[x..x + lit]);
                    x += lit;
                }
            }
        }
    }
    out
}

fn build_synthetic_bsp(entities: &[u8], texdata: &[u8]) -> Vec<u8> {
    let header_len = 8 + BSP_LUMP_COUNT * 16 + 4;
    let mut lumps_data: BTreeMap<usize, &[u8]> = BTreeMap::new();
    lumps_data.insert(LUMP_ENTITIES, entities);
    lumps_data.insert(43, texdata);

    let mut body = Vec::new();
    let mut dir = [(0u32, 0u32); BSP_LUMP_COUNT];
    for (&idx, &data) in &lumps_data {
        let off = (header_len + body.len()) as u32;
        body.extend_from_slice(data);
        while !body.len().is_multiple_of(4) {
            body.push(0);
        }
        dir[idx] = (off, data.len() as u32);
    }

    let mut bsp = Vec::with_capacity(header_len + body.len());
    bsp.extend_from_slice(BSP_MAGIC);
    bsp.extend_from_slice(&20u32.to_le_bytes());
    for (off, len) in dir {
        bsp.extend_from_slice(&off.to_le_bytes());
        bsp.extend_from_slice(&len.to_le_bytes());
        bsp.extend_from_slice(&0u32.to_le_bytes());
        bsp.extend_from_slice(&[0u8; 4]);
    }
    bsp.extend_from_slice(&1u32.to_le_bytes());
    bsp.extend_from_slice(&body);
    bsp
}

fn build_huge_terrain_map(half_extent: f64) -> Map {
    let mut map = Map::sealed_test_room().expect("sealed room");
    let mut disp_block = Block::from_aabb(
        "huge_disp",
        DVec3::new(-half_extent, -half_extent, -64.0),
        DVec3::new(half_extent, half_extent, 0.0),
        "nature/grassfloor002a",
    )
    .expect("huge block");
    for face in &mut disp_block.faces {
        if face.plane.normal.z > 0.9 {
            face.displacement = Some(Arc::new(
                DisplacementGrid::flat(2, [-half_extent, -half_extent, 0.0]).expect("disp grid"),
            ));
        }
    }
    let mut sky_forest = Block::from_aabb(
        "sky_forest",
        DVec3::new(-half_extent, -half_extent, -128.0),
        DVec3::new(half_extent, half_extent, -96.0),
        "omni_sky/skybox_forest_v1",
    )
    .expect("sky forest block");
    for face in &mut sky_forest.faces {
        if face.plane.normal.z > 0.9 {
            face.displacement = Some(Arc::new(
                DisplacementGrid::flat(2, [-half_extent, -half_extent, -96.0]).expect("sky disp"),
            ));
        }
    }
    map.blocks.push(disp_block);
    map.blocks.push(sky_forest);
    map
}

#[test]
fn half_float_roundtrip_handles_special_values() {
    for &v in &[0.0f32, 1.0, -2.5, 0.5, 65_504.0, 1e-4, 5.96e-8] {
        let back = f16_to_f32(f32_to_f16(v));
        let tol = (v.abs() * 0.01).max(1e-6);
        assert!((back - v).abs() <= tol, "v={v} back={back}");
    }
    assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
    assert!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)).is_infinite());
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
}

#[test]
fn panorama_rle_hdr_converts_to_hdr_and_ldr_skyboxes_with_sun_and_cubemap_load() {
    let tmp = TempDir::new("pano_hdr");
    let hdr_bytes = build_synthetic_rle_hdr(64, 32, 32, 8);
    let pano = load_panorama_bytes(&hdr_bytes, "hdr").expect("decode synthetic RLE HDR");
    assert!(pano.is_hdr);
    assert_eq!((pano.width, pano.height), (64, 32));

    // HDR RGBA16F with LDR fallback.
    let hdr_root = tmp.path.join("hdr_proj");
    let hdr_res = convert_panorama_to_skybox(
        &pano,
        &hdr_root,
        &PanoramaConvertOptions {
            skyname: "omni_test_hdr".to_owned(),
            face_size: 64,
            format: PanoramaVtfFormat::HdrRgba16f,
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            write_ldr_fallback: true,
        },
    )
    .expect("convert HDR skybox");
    assert_eq!(hdr_res.vmt_paths.len(), 6);
    assert_eq!(hdr_res.vtf_paths.len(), 12);
    assert!(hdr_res.is_hdr);
    // Sun placed at (x=w/2, y=h/4) -> ~45° elevation (pitch ~ -45°), azimuth ~ 0° (yaw ~ 180°).
    assert!(
        (hdr_res.atmosphere.sun_pitch_deg + 45.0).abs() < 12.0,
        "unexpected pitch: {}",
        hdr_res.atmosphere.sun_pitch_deg
    );
    assert!(
        (hdr_res.atmosphere.sun_yaw_deg - 180.0).abs() < 15.0,
        "unexpected yaw: {}",
        hdr_res.atmosphere.sun_yaw_deg
    );

    let up_vtf = fs::read(hdr_res.output_dir.join("omni_test_hdrup.vtf")).unwrap();
    let vtf_hdr = parse_vtf_header(&up_vtf).expect("parse HDR VTF header");
    assert_eq!(vtf_hdr.format, FORMAT_RGBA16161616F as i32);
    assert_eq!((vtf_hdr.version_major, vtf_hdr.version_minor), (7, 2));
    assert_eq!((vtf_hdr.width, vtf_hdr.height, vtf_hdr.depth), (64, 64, 1));
    let decoded_up = decode_vtf_rgba8(&up_vtf).expect("decode HDR RGBA16F VTF");
    assert_eq!(decoded_up.rgba8.len(), 64 * 64 * 4);
    assert!(decoded_up.rgba8.iter().any(|&b| b > 40));

    // HDR-only skybox (no $basetexture in VMT) loaded via MaterialLibrary fallback.
    let hdr_only_root = tmp.path.join("hdr_only");
    let hdr_only = convert_panorama_to_skybox(
        &pano,
        &hdr_only_root,
        &PanoramaConvertOptions {
            skyname: "omni_hdronly".to_owned(),
            face_size: 64,
            format: PanoramaVtfFormat::HdrRgba16f,
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            write_ldr_fallback: false,
        },
    )
    .expect("convert HDR-only skybox");
    for suf in SKYBOX_CUBE_SUFFIXES {
        let vmt_p = hdr_only.output_dir.join(format!("omni_hdronly{suf}.vmt"));
        fs::write(
            vmt_p,
            format!(
                "\"Sky\"\n{{\n\t\"$hdrbasetexture\" \"skybox/omni_hdronly{suf}\"\n\t\"$nofog\" \"1\"\n}}\n"
            ),
        )
        .unwrap();
    }

    let mut mats = MaterialLibrary::from_sources(Vec::new(), Vec::new());
    mats.add_custom_root(hdr_only_root);
    assert!(mats.list_skyboxes().contains(&"omni_hdronly".to_owned()));
    assert!(mats.is_custom_skybox("omni_hdronly"));
    assert!(!mats.is_custom_skybox("missing_sky"));
    let cube = mats
        .load_skybox_cubemap("omni_hdronly")
        .expect("decode HDR-only cubemap via $hdrbasetexture fallback");
    assert_eq!(cube.face_size, 64);
    assert!(cube.faces_rgba8.iter().all(|f| f.len() == 64 * 64 * 4));

    // LDR BGR888 conversion.
    let ldr_root = tmp.path.join("ldr_proj");
    let ldr_res = convert_panorama_to_skybox(
        &pano,
        &ldr_root,
        &PanoramaConvertOptions {
            skyname: "omni_test_ldr".to_owned(),
            face_size: 64,
            format: PanoramaVtfFormat::LdrBgr888,
            exposure_ev: 0.0,
            rotation_deg: 45.0,
            write_ldr_fallback: false,
        },
    )
    .expect("convert LDR skybox");
    assert_eq!(ldr_res.vtf_paths.len(), 6);
    assert_eq!(ldr_res.vmt_paths.len(), 6);
    let ft_ldr = fs::read(ldr_res.output_dir.join("omni_test_ldrft.vtf")).unwrap();
    let img_ldr = decode_vtf_rgba8(&ft_ldr).expect("decode LDR BGR888 skybox VTF");
    assert_eq!((img_ldr.width, img_ldr.height), (64, 64));
}

#[test]
fn detail_vbsp_budget_clamps_on_24k_terrain_and_assets_decode_cleanly() {
    let tmp = TempDir::new("detail_assets");
    let huge = build_huge_terrain_map(12_288.0);
    let budget = estimate_and_clamp_detail_budget(&huge, 120, 1400);
    assert!(
        budget.clamped,
        "huge 24k terrain must clamp densities: {budget:?}"
    );
    assert!(budget.within_limit);
    assert!(budget.estimated_sprites <= DETAIL_SPRITE_SAFE_BUDGET);
    assert!(budget.grass_density < 120 && budget.skybox_tree_density < 1400);

    let staged = write_paket_63b_world_assets(&tmp.path, &huge, "180 195 215", None, None)
        .expect("stage 6.3b world assets");
    let vbsp_text = fs::read_to_string(&staged.detail_vbsp_path).unwrap();
    assert!(vbsp_text.contains("grass02c"));
    assert!(vbsp_text.contains(SKYBOX_TREES_DETAIL_TYPE));
    assert!(
        skybox_forest_vmt_text()
            .contains(&format!("\"%detailtype\" \"{SKYBOX_TREES_DETAIL_TYPE}\""))
    );

    let detail_vtf = fs::read(&staged.detail_vtf_path).unwrap();
    let detail_hdr = parse_vtf_header(&detail_vtf).unwrap();
    assert_eq!(detail_hdr.format, FORMAT_BGRA8888 as i32);
    let detail_img = decode_vtf_rgba8(&detail_vtf).expect("decode detailsprites_v2.vtf");
    assert_eq!((detail_img.width, detail_img.height), (1024, 1024));

    let fade_img = decode_vtf_rgba8(&fs::read(&staged.skybox_fade_vtf).unwrap())
        .expect("decode skyboxfade VTF");
    assert_eq!(fade_img.width, 256);
    assert_eq!(staged.cloud_abyss_vtfs.len(), 2);
    for cloud_vtf in &staged.cloud_abyss_vtfs {
        let img = decode_vtf_rgba8(&fs::read(cloud_vtf).unwrap()).expect("decode cloud VTF");
        assert_eq!((img.width, img.height), (256, 256));
    }
}

#[test]
fn foliage_rad_has_zero_comments_and_lists_map_foliage_props() {
    let tmp = TempDir::new("foliage_rad");
    let mut map = Map::sealed_test_room().expect("sealed room");
    map.entities.push(
        Entity::point("t1", "prop_static")
            .with_property("model", "models\\custom\\my_pine_tree.mdl"),
    );
    map.entities.push(
        Entity::point("c1", "prop_static").with_property("model", "models/props_c17/crate01.mdl"),
    );

    let rad_text = build_foliage_rad_text(&map);
    assert!(!rad_text.contains("//"), "VRAD rejects // comments");
    assert!(rad_text.contains("forcetextureshadow custom/my_pine_tree.mdl\n"));
    assert!(!rad_text.contains("crate01.mdl"));

    let (rad_path, count) = write_foliage_rad(&tmp.path, &map).expect("write foliage rad");
    assert!(rad_path.is_file());
    assert!(count >= 16);

    let tc = CompilerToolchain {
        vbsp: PathBuf::from("/sdk/bin/vbsp++.exe"),
        vvis: Some(PathBuf::from("/sdk/bin/vvis++.exe")),
        vrad: Some(PathBuf::from("/sdk/bin/vrad++.exe")),
        is_plusplus: true,
        runtime: CompilerRuntime::Wine,
        launcher: vec!["wine".to_owned()],
        env_overrides: Vec::new(),
    };
    let steps = build_compile_steps_with_lights(
        &tc,
        &tmp.path.join("map.vmf"),
        &tmp.path.join("empires"),
        NativeCompileProfile::FinalLdrHdr,
        &CustomCompileFlags::default(),
        Some(&rad_path),
    )
    .expect("compile steps with -lights");
    for stage in ["vrad_ldr", "vrad_hdr"] {
        let step = steps.iter().find(|s| s.stage == stage).unwrap();
        let pos = step
            .args
            .iter()
            .position(|a| a == "-lights")
            .expect("-lights flag");
        assert!(step.args[pos + 1].ends_with("omni_foliage.rad"));
    }
}

#[test]
fn autopak_packs_skybox_detail_vbsp_sprites_and_cubemap_bake_plan_works() {
    let tmp = TempDir::new("autopak_63b");
    let game_dir = tmp.path.join("empires");
    let asset_root = tmp.path.join("proj_assets");
    fs::create_dir_all(&game_dir).unwrap();
    fs::write(game_dir.join("gameinfo.txt"), "\"GameInfo\" {}\n").unwrap();

    let pano = load_panorama_bytes(&build_synthetic_rle_hdr(64, 32, 32, 8), "hdr").unwrap();
    convert_panorama_to_skybox(
        &pano,
        &asset_root,
        &PanoramaConvertOptions {
            skyname: "omni_pak_sky".to_owned(),
            face_size: 64,
            format: PanoramaVtfFormat::HdrRgba16f,
            exposure_ev: 0.0,
            rotation_deg: 0.0,
            write_ldr_fallback: true,
        },
    )
    .unwrap();
    let map = Map::sealed_test_room().unwrap();
    let staged =
        write_paket_63b_world_assets(&asset_root, &map, "180 195 215", None, None).unwrap();
    let fade_mat = format!(
        "omni_sky/{}",
        staged
            .skybox_fade_vmt
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap()
    );

    let entities = format!(
        "{{\n\"classname\" \"worldspawn\"\n\"skyname\" \"omni_pak_sky\"\n\"detailvbsp\" \"{DETAIL_VBSP_FILENAME}\"\n\"detailmaterial\" \"{COMBINED_DETAIL_MATERIAL}\"\n}}\n"
    );
    let texdata = format!("{fade_mat}\0");
    let bsp_path = tmp.path.join("emp_p63b.bsp");
    fs::write(
        &bsp_path,
        build_synthetic_bsp(entities.as_bytes(), texdata.as_bytes()),
    )
    .unwrap();

    let report = auto_pack_bsp(&AutoPakRequest {
        bsp_path: bsp_path.clone(),
        game_dir: game_dir.clone(),
        search_roots: vec![asset_root],
        map_name: Some("emp_p63b".to_owned()),
    })
    .expect("auto_pack_bsp");
    assert!(report.missing.is_empty(), "missing={:?}", report.missing);
    assert!(report.packed.contains(&DETAIL_VBSP_FILENAME.to_owned()));
    assert!(
        report
            .packed
            .contains(&format!("materials/{COMBINED_DETAIL_MATERIAL}.vtf"))
    );
    assert!(report.packed.contains(&format!("materials/{fade_mat}.vtf")));
    assert!(
        report
            .packed
            .contains(&"materials/skybox/omni_pak_skyup.vtf".to_owned())
    );
    assert!(
        report
            .packed
            .contains(&"materials/skybox/omni_pak_skyup_ldr.vtf".to_owned())
    );

    // Verify Lump-40 cubemap VTF counting and deterministic two-pass HDR+LDR plan.
    let base_bsp = fs::read(&bsp_path).unwrap();
    let with_cubes = pack_files_into_bsp_bytes(
        &base_bsp,
        &[
            ("materials/maps/emp_p63b/c0_0_64.vtf", b"LDR"),
            ("materials/maps/emp_p63b/c0_0_64.hdr.vtf", b"HDR"),
            ("materials/maps/emp_p63b/c128_-64_32.hdr.vtf", b"HDR2"),
        ],
    )
    .unwrap();
    fs::write(&bsp_path, with_cubes).unwrap();
    assert_eq!(inspect_bsp_packed_cubemaps(&bsp_path).unwrap(), (1, 2));

    let fake_client = if cfg!(windows) { "hl2.exe" } else { "hl2.sh" };
    fs::write(tmp.path.join(fake_client), b"stub").unwrap();
    let plan = plan_cubemap_bake("emp_p63b", &game_dir, &bsp_path, true, true);
    assert_ne!(plan.mode, CubemapBakeMode::Unavailable);
    assert_eq!(plan.bsp_path, bsp_path);
    assert_eq!(plan.passes.len(), 2);
    assert_eq!((plan.passes[0].hdr_level, plan.passes[1].hdr_level), (2, 0));
    assert!(plan.passes[0].script_text.contains("buildcubemaps"));
    assert!(plan.passes[1].script_text.contains("mat_specular 0"));

    // Verify plan_cubemap_bake prefers game_dir/maps/<map>.bsp when deployed.
    let deployed = game_dir.join("maps").join("emp_p63b.bsp");
    fs::create_dir_all(deployed.parent().unwrap()).unwrap();
    fs::copy(&bsp_path, &deployed).unwrap();
    let plan_dep = plan_cubemap_bake("emp_p63b", &game_dir, &bsp_path, true, false);
    assert_eq!(plan_dep.bsp_path, deployed);
}

#[test]
fn audit_fixes_fog_hex_inline_vbsp_premult_mips_and_cubemap_12_seams() {
    // 1. Fog hex parity across omni-map and omni-source (empty & decimal strings).
    for fog in ["", "184.6 203.9 225.5", "10 20 30"] {
        let map_fade = omni_map::skybox_fade_material_name(fog);
        assert!(skybox_fade_vmt_text(fog).contains(&format!("\"{map_fade}\"")));
        let map_c0 = omni_map::cloud_abyss_sea_material_name(fog, 0);
        assert!(cloud_abyss_sea_vmt_text(fog, 0).contains(&format!("\"{map_c0}\"")));
        assert!(decode_vtf_rgba8(&generate_skybox_fade_vtf(fog, 32).unwrap()).is_ok());
    }

    // 2. Inline-brace detail.vbsp stripping replaces grass02c { ... } cleanly.
    let stock_inline = "detail\n{\n\tgrass02c { \"density\" \"55\" }\n\tkeep_me\n\t{\n\t\t\"density\" \"10\"\n\t}\n}\n";
    let rebuilt = build_detail_vbsp_text(Some(stock_inline), 80, 900);
    assert_eq!(rebuilt.matches("grass02c").count(), 1);
    assert!(rebuilt.contains("keep_me"));
    assert!(rebuilt.contains(SKYBOX_TREES_DETAIL_TYPE));

    // 3. Premultiplied alpha-weighted mipmaps avoid dark RGB fringe bleed on transparent pixels.
    let mut px = vec![0u8; 4 * 4 * 4];
    for p in px.chunks_exact_mut(4) {
        p.copy_from_slice(&[0, 0, 0, 0]);
    }
    px[0..4].copy_from_slice(&[200, 120, 40, 255]);
    let mip_vtf = encode_vtf_72_bgra8888_mipmapped(4, 4, &px, 0x2000).unwrap();
    // 1x1 smallest mip sits right at offset 80 in BGRA order.
    assert_eq!(&mip_vtf[80..84], &[40, 120, 200, 16]);

    // 4. All 12 Source cubemap seams are continuous & sun direction aligns with Source axes.
    let hdr_bytes = build_synthetic_rle_hdr(128, 64, 64, 21); // phi=0 (+X = rt), elev~+30°
    let pano = load_panorama_bytes(&hdr_bytes, "hdr").unwrap();
    let atmo = extract_panorama_atmosphere(&pano, 0.0);
    assert!((atmo.sun_pitch_deg + 30.0).abs() < 10.0);
    assert!((atmo.sun_yaw_deg - 180.0).abs() < 12.0);
    let tmp = TempDir::new("seam_check");
    let opts = PanoramaConvertOptions {
        skyname: "seam_sky".to_owned(),
        face_size: 64,
        format: PanoramaVtfFormat::LdrBgr888,
        write_ldr_fallback: false,
        ..PanoramaConvertOptions::default()
    };
    let res = convert_panorama_to_skybox(&pano, &tmp.path, &opts).unwrap();
    let faces: BTreeMap<&str, Vec<u8>> = SKYBOX_CUBE_SUFFIXES
        .into_iter()
        .map(|s| {
            let b = fs::read(res.output_dir.join(format!("seam_sky{s}.vtf"))).unwrap();
            (s, decode_vtf_rgba8(&b).unwrap().rgba8)
        })
        .collect();
    let px_at = |f: &str, x: usize, y: usize| {
        let i = (y * 64 + x) * 4;
        [0, 1, 2].map(|c| i32::from(faces[f][i + c]))
    };
    let dmax = |a: [i32; 3], b: [i32; 3]| (0..3).map(|c| (a[c] - b[c]).abs()).max().unwrap();
    for t in 0..64 {
        let r = 63 - t;
        let seams = [
            dmax(px_at("rt", 63, t), px_at("ft", 0, t)),
            dmax(px_at("ft", 63, t), px_at("lf", 0, t)),
            dmax(px_at("lf", 63, t), px_at("bk", 0, t)),
            dmax(px_at("bk", 63, t), px_at("rt", 0, t)),
            dmax(px_at("up", t, 63), px_at("rt", t, 0)),
            dmax(px_at("up", 63, t), px_at("ft", r, 0)),
            dmax(px_at("up", t, 0), px_at("lf", r, 0)),
            dmax(px_at("up", 0, t), px_at("bk", t, 0)),
            dmax(px_at("dn", t, 0), px_at("rt", t, 63)),
            dmax(px_at("dn", 63, t), px_at("ft", t, 63)),
            dmax(px_at("dn", t, 63), px_at("lf", r, 63)),
            dmax(px_at("dn", 0, t), px_at("bk", r, 63)),
        ];
        for (idx, d) in seams.into_iter().enumerate() {
            assert!(d <= 24, "seam {idx} mismatch at t={t}: delta={d}");
        }
    }
    let peak = |f: &str| {
        faces[f]
            .chunks_exact(4)
            .map(|p| i32::from(p[0]) + i32::from(p[1]) + i32::from(p[2]))
            .max()
            .unwrap()
    };
    assert!(peak("rt") > peak("lf") + 60 && peak("rt") > peak("ft") + 60);
    assert!(peak("rt") > peak("bk") + 60);
}
