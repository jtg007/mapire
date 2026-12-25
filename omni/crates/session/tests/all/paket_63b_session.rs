//! Paket 6.3b end-to-end session tests: full world finishing pipeline, HDR panorama skybox
//! import + live `AssetCatalog` registration, undivided `sky_camera` fog sync, `stage_paket_63b_assets`,
//! `auto_pack_bsp`, `Session::run_checks()` zero errors, cubemap bake plan, and Undo/Redo.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs};

use omni_session::{
    AtmosphereFinishConfig, COMBINED_DETAIL_MATERIAL, Command, CubemapBakeMode,
    DETAIL_VBSP_FILENAME, DescribeKind, FOLIAGE_RAD_FILENAME, FORMAT_RGBA16161616F,
    PanoramaConvertOptions, PanoramaVtfFormat, RopeChainSpec, Session, Severity, SkyboxRingConfig,
    TracktrainSpec, VisHelperConfig, WeatherKind, WeatherSpec, WorldFxSpec, canonical_map_hash,
    describe_topic, global_asset_catalog, load_panorama_bytes, parse_commands_json,
};
use omni_source::{
    AutoPakRequest, BSP_LUMP_COUNT, BSP_MAGIC, LUMP_ENTITIES, auto_pack_bsp, parse_vtf_header,
};
use serde_json::Value;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let p = env::temp_dir().join(format!(
            "omni_63b_sess_{tag}_{}_{}",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn encode_rgbe(r: f32, g: f32, b: f32) -> [u8; 4] {
    let peak = r.max(g).max(b);
    if peak < 1e-32 {
        return [0, 0, 0, 0];
    }
    let exp = peak.log2().floor() as i32 + 1;
    let scale = 2.0f32.powi(-exp) * 255.999;
    [
        (r * scale).clamp(0.0, 255.0) as u8,
        (g * scale).clamp(0.0, 255.0) as u8,
        (b * scale).clamp(0.0, 255.0) as u8,
        (exp + 128).clamp(0, 255) as u8,
    ]
}

fn build_synthetic_rle_hdr(w: usize, h: usize) -> Vec<u8> {
    let mut out = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
    let mut row = vec![[0u8; 4]; w];
    for y in 0..h {
        let v = y as f32 / (h - 1).max(1) as f32;
        for (x, px) in row.iter_mut().enumerate() {
            let dx = x as f32 - (w as f32 * 0.5);
            let dy = y as f32 - (h as f32 * 0.25);
            *px = if (dx * dx + dy * dy).sqrt() <= 2.2 {
                encode_rgbe(24.0, 20.0, 14.0)
            } else if v < 0.55 {
                encode_rgbe(0.40, 0.56, 0.88)
            } else {
                encode_rgbe(0.18, 0.16, 0.12)
            };
        }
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
                    out.push(128 + run as u8);
                    out.push(chan[x]);
                    x += run;
                } else {
                    let start = x;
                    let mut lit = 0usize;
                    while x < w && lit < 128 {
                        let same = (x..w).take(4).all(|i| chan[i] == chan[x]) && x + 4 <= w;
                        if same {
                            break;
                        }
                        x += 1;
                        lit += 1;
                    }
                    out.push(lit as u8);
                    out.extend_from_slice(&chan[start..start + lit]);
                }
            }
        }
    }
    out
}

fn build_synthetic_bsp(entities: &[u8], texdata_str: &[u8]) -> Vec<u8> {
    let mut dir = [(0u32, 0u32); BSP_LUMP_COUNT];
    let header_len = 8 + BSP_LUMP_COUNT * 16 + 4;
    let mut body = Vec::new();
    for (idx, data) in [(LUMP_ENTITIES, entities), (43usize, texdata_str)] {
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

#[test]
fn end_to_end_paket_63b_pipeline_panorama_staging_autopak_checks_and_undo() {
    let tmp = TempDir::new("e2e");
    let proj_dir = tmp.0.join("emp_p63b_proj");
    let game_dir = tmp.0.join("empires");
    fs::create_dir_all(&game_dir).unwrap();
    fs::write(game_dir.join("gameinfo.txt"), "\"GameInfo\" {}\n").unwrap();

    let mut sess = Session::new_empires_starter_in(&proj_dir).expect("starter project");
    let hash_start = canonical_map_hash(sess.map());

    sess.apply(&[Command::Build3dSkyboxRing {
        config: SkyboxRingConfig {
            include_abyss_cloud_sea: true,
            include_skybox_fade: true,
            ..SkyboxRingConfig::default()
        },
    }])
    .expect("build 3d skybox ring");
    sess.apply(&[Command::ApplyAtmosphereFinish {
        config: AtmosphereFinishConfig::default(),
    }])
    .expect("apply atmosphere finish");
    sess.apply(&[Command::PlaceVisHelpers {
        config: VisHelperConfig::default(),
    }])
    .expect("place vis helpers");
    sess.apply(&[
        Command::PlaceWorldFx {
            spec: WorldFxSpec::RopeChain(RopeChainSpec {
                name_prefix: "bridge_rope".to_owned(),
                points: vec![[0.0, 0.0, 256.0], [256.0, 0.0, 256.0]],
                ..RopeChainSpec::default()
            }),
        },
        Command::PlaceWorldFx {
            spec: WorldFxSpec::Tracktrain(TracktrainSpec {
                name_prefix: "supply_train".to_owned(),
                points: vec![[-256.0, -256.0, 128.0], [256.0, -256.0, 128.0]],
                ..TracktrainSpec::default()
            }),
        },
        Command::PlaceWorldFx {
            spec: WorldFxSpec::Weather(WeatherSpec {
                kind: WeatherKind::Rain,
                ..WeatherSpec::default()
            }),
        },
    ])
    .expect("place world fx");

    // Import HDR panorama skybox and auto-sync sun/fog/shadow/sky_camera.
    let skyname = format!("omni_sess63b_{}", std::process::id());
    let pano = load_panorama_bytes(&build_synthetic_rle_hdr(64, 32), "hdr").expect("hdr pano");
    let imported = sess
        .import_panorama_skybox(
            &pano,
            &PanoramaConvertOptions {
                skyname: skyname.clone(),
                face_size: 64,
                format: PanoramaVtfFormat::HdrRgba16f,
                exposure_ev: 0.0,
                rotation_deg: 0.0,
                write_ldr_fallback: true,
            },
            true,
        )
        .expect("import panorama");
    assert!(imported.synced_atmosphere);
    assert_eq!(imported.convert.skyname, skyname);
    assert!(global_asset_catalog().is_custom_skybox(&skyname));
    let listed = global_asset_catalog().list_skyboxes();
    assert!(listed.iter().any(|s| s == &skyname));
    assert!(global_asset_catalog().is_custom_skybox(&listed[0]));

    let up_vtf = fs::read(imported.convert.output_dir.join(format!("{skyname}up.vtf"))).unwrap();
    assert_eq!(
        parse_vtf_header(&up_vtf).unwrap().format,
        FORMAT_RGBA16161616F as i32
    );
    let cube = global_asset_catalog()
        .load_skybox_cubemap(&skyname)
        .expect("custom skybox must load in catalog cubemap API");
    assert_eq!(cube.face_size, 64);

    // Hard Source Engine Rule: undivided sky_camera fog parity & master farz >= 49152.
    let fog = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .expect("fog");
    let sky = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "sky_camera")
        .expect("sky_camera");
    let farz: u32 = fog.properties["farz"].parse().expect("farz");
    assert!(farz >= 49_152);
    assert_eq!(
        fog.properties.get("fogenable").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        fog.properties.get("spawnflags").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        sky.properties.get("fogstart"),
        fog.properties.get("fogstart")
    );
    assert_eq!(sky.properties.get("fogend"), fog.properties.get("fogend"));
    assert_eq!(
        sky.properties.get("fogcolor"),
        fog.properties.get("fogcolor")
    );

    // Check report has zero Errors on the finished map.
    let report = sess.run_checks();
    let errors: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.severity == Severity::Error)
        .collect();
    let details: Vec<_> = errors
        .iter()
        .flat_map(|f| f.target_ids.iter())
        .filter_map(|id| sess.map().blocks.iter().find(|b| &b.id == id))
        .map(|b| (b.id.clone(), b.name.clone(), b.bounds().ok()))
        .collect();
    assert!(
        errors.is_empty(),
        "unexpected check errors: {errors:#?} blocks={details:#?}"
    );

    // Budget report + world asset staging + foliage .rad.
    let budget = sess.detail_sprite_budget_report();
    assert!(budget.within_limit);
    let (staged, rad_path, rad_count) = sess
        .stage_paket_63b_assets(&proj_dir, Some(&game_dir))
        .expect("stage 6.3b assets");
    assert!(staged.detail_vbsp_path.is_file());
    assert!(rad_path.ends_with(FOLIAGE_RAD_FILENAME) && rad_count > 0);
    assert!(!fs::read_to_string(&rad_path).unwrap().contains("//"));

    // AutoPak packs custom skybox, detail_omni.vbsp, detailsprites_v2, skyboxfade, and cloud sea.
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
        "{{\n\"classname\" \"worldspawn\"\n\"skyname\" \"{skyname}\"\n\"detailvbsp\" \"{DETAIL_VBSP_FILENAME}\"\n\"detailmaterial\" \"{COMBINED_DETAIL_MATERIAL}\"\n}}\n"
    );
    let bsp_path = tmp.0.join("emp_p63b.bsp");
    fs::write(
        &bsp_path,
        build_synthetic_bsp(entities.as_bytes(), format!("{fade_mat}\0").as_bytes()),
    )
    .unwrap();
    let pak = auto_pack_bsp(&AutoPakRequest {
        bsp_path: bsp_path.clone(),
        game_dir: game_dir.clone(),
        search_roots: vec![proj_dir.clone()],
        map_name: Some("emp_p63b".to_owned()),
    })
    .expect("auto_pack_bsp");
    assert!(pak.missing.is_empty(), "missing assets: {:?}", pak.missing);
    assert!(pak.packed.contains(&DETAIL_VBSP_FILENAME.to_owned()));
    assert!(
        pak.packed
            .contains(&format!("materials/skybox/{skyname}up.vtf"))
    );

    // Cubemap bake plan detects stub client cleanly.
    let fake_client = if cfg!(windows) { "hl2.exe" } else { "hl2.sh" };
    fs::write(tmp.0.join(fake_client), b"stub").unwrap();
    let plan = sess.plan_cubemap_bake_for_bsp(&game_dir, &bsp_path, true, true);
    assert_ne!(plan.mode, CubemapBakeMode::Unavailable);
    assert_eq!(plan.passes.len(), 2);

    // Full Undo/Redo back to starter map hash!
    let hash_final = canonical_map_hash(sess.map());
    let mut steps = 0usize;
    while sess.history().can_undo() {
        sess.undo().expect("undo");
        steps += 1;
    }
    assert_eq!(steps, 5);
    assert_eq!(canonical_map_hash(sess.map()), hash_start);
    for _ in 0..steps {
        sess.redo().expect("redo");
    }
    assert_eq!(canonical_map_hash(sess.map()), hash_final);

    // Reopen registers project custom skybox root automatically.
    sess.save().expect("save");
    drop(sess);
    let reopened = Session::open(&proj_dir).expect("reopen");
    assert!(global_asset_catalog().is_custom_skybox(&skyname));
    assert_eq!(
        reopened
            .map()
            .world_properties
            .get("skyname")
            .map(String::as_str),
        Some(skyname.as_str())
    );
}

#[test]
fn describe_covers_all_paket_63b_commands() {
    let all = describe_topic(DescribeKind::Command, "all").expect("describe all");
    for name in [
        "build_3d_skybox_ring",
        "apply_atmosphere_finish",
        "place_vis_helpers",
        "resize_map",
        "place_world_fx",
    ] {
        assert!(all.topics.iter().any(|t| t == name), "missing `{name}`");
        let ex = describe_topic(DescribeKind::Command, name)
            .expect("doc")
            .example
            .expect("example");
        assert_eq!(
            parse_commands_json(&Value::Array(vec![ex]))
                .expect("parse example")
                .len(),
            1
        );
    }
}
