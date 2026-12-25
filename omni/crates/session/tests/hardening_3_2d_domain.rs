//! Paket `3.2d` regression tests for Block 4 (`omni-map` central Empires rules, foliage 2-flag
//! Auto-Fix, VIS-splitter displacement exclusion, 126-luxel displacement `lightmap_scale`,
//! `atmosphere.rs` origin preservation & `sky_camera` sync, `bsp_pak.rs` Deflate/LZMA support,
//! and `omni-logic` `!caller` vs `!self` + `logic_timer` toggle dedup).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec2;
use omni_map::{
    BANNED_STATIC_MODEL_SUBSTRINGS, ROCKCLIFF_SAFE_SKIN, four_tier_fade_distances,
    is_foliage_model, safe_default_skin_for_model,
};
use omni_session::{
    AtmospherePreset, BlockSpec, Command, DisplacementConfig, HeightField, IoConnection,
    PositionSpec, Session, TerrainGenConfig, analyze_bsp_budget, pack_files_into_bsp_bytes,
    parse_dispinfo_vmf,
};
use omni_source::{BannedModelsConfig, LUMP_PAKFILE, generate_cubemap_grid, parse_bsp_header};
use omni_terrain::build_displacement_patches;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_32d_dom_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn flat_power2_dispinfo(start: [f64; 3]) -> String {
    let mut rows = String::new();
    let mut dists = String::new();
    for r in 0..5 {
        rows.push_str(&format!(
            "\t\t\"row{r}\" \"0 0 1 0 0 1 0 0 1 0 0 1 0 0 1\"\n"
        ));
        dists.push_str(&format!("\t\t\"row{r}\" \"0 0 0 0 0\"\n"));
    }
    format!(
        "dispinfo\n{{\n\t\"power\" \"2\"\n\t\"startposition\" \"[{} {} {}]\"\n\t\"elevation\" \"0\"\n\tnormals\n\t{{\n{rows}\t}}\n\tdistances\n\t{{\n{dists}\t}}\n}}",
        start[0], start[1], start[2]
    )
}

#[test]
fn empires_rules_foliage_autofix_vis_disp_exclusion_lightmap_scale_and_atmosphere_fixes() {
    let toml_cfg = BannedModelsConfig::load_default().expect("load banned_models.toml");
    assert_eq!(
        BANNED_STATIC_MODEL_SUBSTRINGS,
        toml_cfg
            .banned_static_substrings
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .as_slice()
    );
    assert_eq!(
        safe_default_skin_for_model("models/canyonrocks/rockcliff_cluster01b.mdl"),
        ROCKCLIFF_SAFE_SKIN
    );
    assert!(!is_foliage_model("models/buildings/alpine_bunker.mdl"));
    assert!(!is_foliage_model("models/props/street_lamp01.mdl"));
    assert!(!is_foliage_model("models/weapons/napalm_pod.mdl"));
    assert!(is_foliage_model(
        "models/common/props_foliage/pine_tall01.mdl"
    ));

    // Monotonic 4-tier fade distances across all 5 radius buckets.
    let tiers = [40.0, 120.0, 220.0, 400.0, 700.0].map(four_tier_fade_distances);
    for pair in tiers.windows(2) {
        assert!(pair[0].0 < pair[1].0 && pair[0].1 < pair[1].1);
        assert!(pair[0].0 < pair[0].1);
    }

    // Large 2048x2048 HU displacement tiles (8192 / 4) get safe `lightmap_scale >= 32` (<= 124 luxels).
    let hf = HeightField::generate(&TerrainGenConfig {
        width: 9,
        height: 9,
        world_min: DVec2::ZERO,
        world_max: DVec2::splat(8192.0),
        base_z: 0.0,
        amplitude_hu: 96.0,
        ..TerrainGenConfig::default()
    });
    let (disp_blocks, _) =
        build_displacement_patches(&hf, &[], &DisplacementConfig::default()).unwrap();
    let disp_face = disp_blocks[0]
        .faces
        .iter()
        .find(|f| f.displacement.is_some())
        .unwrap();
    assert!(
        disp_face.lightmap_scale >= 32,
        "2048 HU displacement tile must raise lightmap_scale >= 32, got {}",
        disp_face.lightmap_scale
    );

    // Foliage Guardian Auto-Fix sets BOTH `disableselfshadowing=1` AND `ignorenormals=1`,
    // and small displacement blocks are NEVER converted into `func_detail` VIS splitters!
    let mut sess = Session::new_empires_starter().unwrap();
    sess.apply(&[
        Command::Object {
            name: Some("bad_tree".to_owned()),
            classname: "prop_static".to_owned(),
            origin: Some(PositionSpec::absolute(256.0, 256.0, 64.0)),
            properties: BTreeMap::from([(
                "model".to_owned(),
                "models/common/props_foliage/pine_tree01.mdl".to_owned(),
            )]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
        Command::Block {
            name: Some("small_disp_mound".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(320.0, 320.0, 0.0),
                size: [32.0, 32.0, 16.0],
                material: Some("NATURE/DIRTFLOOR001A".to_owned()),
            },
        },
    ])
    .unwrap();

    let tmp = TempDir::new("disp_vis");
    let vmf_path = tmp.path().join("disp_vis.vmf");
    sess.export_vmf(&vmf_path).unwrap();
    let mut map_vmf = omni_source::read_vmf(&vmf_path).unwrap();
    let dblk = map_vmf
        .blocks
        .iter_mut()
        .find(|b| b.faces.iter().any(|f| f.material.contains("DIRTFLOOR")))
        .unwrap();
    let dblk_id = dblk.id.clone();
    dblk.faces[0].displacement = Some(Arc::new(
        parse_dispinfo_vmf(&flat_power2_dispinfo([320.0, 320.0, 16.0])).unwrap(),
    ));
    let vmf2 = tmp.path().join("disp_vis2.vmf");
    omni_source::write_vmf(&map_vmf, &vmf2).unwrap();
    let mut sess2 = Session::import_vmf(&vmf2).unwrap();

    let fix_summary = sess2
        .apply_suggested_fixes(Some(&[
            "foliage_missing_vrad_flags".to_owned(),
            "shielded_micro_brush_vis_splitter".to_owned(),
        ]))
        .unwrap();
    assert!(
        fix_summary
            .applied_codes
            .contains(&"foliage_missing_vrad_flags".to_owned())
    );
    let fixed_tree = sess2
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "prop_static")
        .unwrap();
    assert_eq!(
        fixed_tree
            .properties
            .get("disableselfshadowing")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        fixed_tree
            .properties
            .get("ignorenormals")
            .map(String::as_str),
        Some("1")
    );
    assert!(
        sess2.map().blocks.iter().any(|b| b.id == dblk_id),
        "displacement block must NEVER be converted into func_detail by VIS-splitter Auto-Fix"
    );

    // Atmosphere preserves existing interior entity origins, syncs existing `sky_camera`
    // even when `add_sky_camera == false`, and `generate_cubemap_grid` sits above floor top.
    let mut atmo_sess = Session::new_empires_starter().unwrap();
    let sun_before = atmo_sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "light_environment")
        .unwrap()
        .origin()
        .unwrap();
    atmo_sess
        .apply_atmosphere_preset(AtmospherePreset::AlpineNoon, true, false)
        .unwrap();
    atmo_sess
        .apply_atmosphere_preset(AtmospherePreset::DuskAssault, false, false)
        .unwrap();
    let sun_after = atmo_sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "light_environment")
        .unwrap()
        .origin()
        .unwrap();
    assert_eq!(
        sun_before, sun_after,
        "existing sun origin must be preserved"
    );
    let fog = atmo_sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .unwrap();
    let sky_cam = atmo_sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "sky_camera")
        .unwrap();
    assert_eq!(
        sky_cam.properties.get("fogstart"),
        fog.properties.get("fogstart"),
        "existing sky_camera undivided fogstart must sync even when add_sky_camera=false"
    );
    let cubemaps = generate_cubemap_grid(atmo_sess.map(), 2048.0, 64.0);
    assert!(!cubemaps.is_empty());
    assert!(cubemaps.iter().all(|c| c.origin().unwrap().z >= 63.9));
}

#[test]
fn bsp_pak_preserves_deflate_entries_decodes_lzma_budget_and_logic_handles_caller_and_timer() {
    let hdr_len = 8 + 64 * 16 + 4;
    let mut bsp = vec![0u8; hdr_len];
    bsp[0..4].copy_from_slice(b"VBSP");
    bsp[4..8].copy_from_slice(&20i32.to_le_bytes());

    // Lump 1 (`planes`): Valve LZMA header claiming uncompressed size = 200 bytes (10 planes).
    let l1_off = bsp.len() as u32;
    let mut lzma_lump = Vec::new();
    lzma_lump.extend_from_slice(b"LZMA");
    lzma_lump.extend_from_slice(&200u32.to_le_bytes());
    lzma_lump.extend_from_slice(&4u32.to_le_bytes());
    lzma_lump.extend_from_slice(&[0x5D, 0, 0, 0x80, 0, 1, 2, 3, 4]);
    let l1_len = lzma_lump.len() as u32;
    bsp.extend_from_slice(&lzma_lump);
    let l1_hdr = 8 + 16;
    bsp[l1_hdr..l1_hdr + 4].copy_from_slice(&l1_off.to_le_bytes());
    bsp[l1_hdr + 4..l1_hdr + 8].copy_from_slice(&l1_len.to_le_bytes());

    // Lump 40 (`pakfile`): valid ZIP with 1 Deflate entry (`materials/existing.vmt`, method=8).
    while !bsp.len().is_multiple_of(4) {
        bsp.push(0);
    }
    let name = b"materials/existing.vmt";
    let deflate_payload = b"\xcb\x48\xcd\xc9\xc9\x07\x00";
    let mut zip = Vec::new();
    zip.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    zip.extend_from_slice(&20u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&8u16.to_le_bytes());
    zip.extend_from_slice(&[0u8; 4]);
    zip.extend_from_slice(&0x86A6_1036u32.to_le_bytes());
    zip.extend_from_slice(&(deflate_payload.len() as u32).to_le_bytes());
    zip.extend_from_slice(&5u32.to_le_bytes());
    zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(name);
    zip.extend_from_slice(deflate_payload);
    let cd_off = zip.len() as u32;
    zip.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
    zip.extend_from_slice(&20u16.to_le_bytes());
    zip.extend_from_slice(&20u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&8u16.to_le_bytes());
    zip.extend_from_slice(&[0u8; 4]);
    zip.extend_from_slice(&0x86A6_1036u32.to_le_bytes());
    zip.extend_from_slice(&(deflate_payload.len() as u32).to_le_bytes());
    zip.extend_from_slice(&5u32.to_le_bytes());
    zip.extend_from_slice(&(name.len() as u16).to_le_bytes());
    zip.extend_from_slice(&[0u8; 12]);
    zip.extend_from_slice(&0u32.to_le_bytes());
    zip.extend_from_slice(name);
    let cd_len = (zip.len() as u32) - cd_off;
    zip.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    zip.extend_from_slice(&[0u8; 4]);
    zip.extend_from_slice(&1u16.to_le_bytes());
    zip.extend_from_slice(&1u16.to_le_bytes());
    zip.extend_from_slice(&cd_len.to_le_bytes());
    zip.extend_from_slice(&cd_off.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());

    let pak_off = bsp.len() as u32;
    let pak_len = zip.len() as u32;
    bsp.extend_from_slice(&zip);
    let l40_hdr = 8 + LUMP_PAKFILE * 16;
    bsp[l40_hdr..l40_hdr + 4].copy_from_slice(&pak_off.to_le_bytes());
    bsp[l40_hdr + 4..l40_hdr + 8].copy_from_slice(&pak_len.to_le_bytes());

    let budget = analyze_bsp_budget(&bsp).expect("analyze LZMA BSP budget");
    let planes_usage = budget.usages.iter().find(|u| u.name == "planes").unwrap();
    assert_eq!(planes_usage.used, 10);

    let repacked =
        pack_files_into_bsp_bytes(&bsp, &[("materials/new_sky.vmt", b"UnlitGeneric {}")])
            .expect("repack BSP with existing Deflate entry");
    let (_, lumps2) = parse_bsp_header(&repacked).unwrap();
    let pak2 = &repacked[lumps2[LUMP_PAKFILE].offset as usize
        ..(lumps2[LUMP_PAKFILE].offset + lumps2[LUMP_PAKFILE].length) as usize];
    assert!(pak2.windows(name.len()).any(|w| w == name));
    assert!(
        pak2.windows(deflate_payload.len())
            .any(|w| w == deflate_payload)
    );

    // `omni-logic`: `!caller` vs `!self` in multi-hop chain + `logic_timer` Toggle/Disable dedup.
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Object {
            name: Some("btn".to_owned()),
            classname: "func_button".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 0.0)),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: vec![IoConnection {
                output: "OnPressed".to_owned(),
                target: "relay_mid".to_owned(),
                input: "Trigger".to_owned(),
                parameter: String::new(),
                delay: 0.0,
                refire_count: -1,
            }],
        },
        Command::Object {
            name: Some("relay_mid".to_owned()),
            classname: "logic_relay".to_owned(),
            origin: Some(PositionSpec::absolute(32.0, 0.0, 0.0)),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: vec![IoConnection {
                output: "OnTrigger".to_owned(),
                target: " relay_end ".to_owned(),
                input: "Trigger".to_owned(),
                parameter: String::new(),
                delay: 0.0,
                refire_count: -1,
            }],
        },
        Command::Object {
            name: Some("relay_end".to_owned()),
            classname: "logic_relay".to_owned(),
            origin: Some(PositionSpec::absolute(64.0, 0.0, 0.0)),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: vec![IoConnection {
                output: "OnTrigger".to_owned(),
                target: "!caller".to_owned(),
                input: "Disable".to_owned(),
                parameter: String::new(),
                delay: 0.0,
                refire_count: -1,
            }],
        },
        Command::Object {
            name: Some("pulse_timer".to_owned()),
            classname: "logic_timer".to_owned(),
            origin: Some(PositionSpec::absolute(96.0, 0.0, 0.0)),
            properties: BTreeMap::from([
                ("RefireTime".to_owned(), "1.0".to_owned()),
                ("StartDisabled".to_owned(), "0".to_owned()),
            ]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: vec![IoConnection {
                output: "OnTimer".to_owned(),
                target: "tick_counter".to_owned(),
                input: "Add".to_owned(),
                parameter: "1".to_owned(),
                delay: 0.0,
                refire_count: -1,
            }],
        },
        Command::Object {
            name: Some("timer_bounce".to_owned()),
            classname: "logic_relay".to_owned(),
            origin: Some(PositionSpec::absolute(128.0, 0.0, 0.0)),
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: vec![
                IoConnection {
                    output: "OnTrigger".to_owned(),
                    target: "pulse_timer".to_owned(),
                    input: "Disable".to_owned(),
                    parameter: String::new(),
                    delay: 0.1,
                    refire_count: -1,
                },
                IoConnection {
                    output: "OnTrigger".to_owned(),
                    target: "pulse_timer".to_owned(),
                    input: "Enable".to_owned(),
                    parameter: String::new(),
                    delay: 0.2,
                    refire_count: -1,
                },
            ],
        },
        Command::Object {
            name: Some("tick_counter".to_owned()),
            classname: "math_counter".to_owned(),
            origin: Some(PositionSpec::absolute(160.0, 0.0, 0.0)),
            properties: BTreeMap::from([("max".to_owned(), "100".to_owned())]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        },
    ])
    .unwrap();

    let sim_caller = sess.simulate_io_trigger("btn", "OnPressed", 2.0);
    let mid_state = sim_caller
        .final_states
        .values()
        .find(|s| s.targetname == "relay_mid")
        .unwrap();
    let end_state = sim_caller
        .final_states
        .values()
        .find(|s| s.targetname == "relay_end")
        .unwrap();
    assert!(
        mid_state.disabled && !end_state.disabled,
        "!caller on relay_end must disable relay_mid (caller), leaving relay_end (!self) enabled"
    );

    let sim_timer = sess.simulate_io_trigger("timer_bounce", "OnTrigger", 2.5);
    let counter_state = sim_timer
        .final_states
        .values()
        .find(|s| s.targetname == "tick_counter")
        .unwrap();
    assert_eq!(counter_state.received_inputs, 2);
}
