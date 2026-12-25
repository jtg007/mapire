//! Integration tests for Paket 6.3a: BZip2 compressor, Empires map config/briefing,
//! `1024×1024` VTF 7.2 BGR888 minimap with tunnel layer, 3D-skybox exclusion, and atomic release bundle.

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity};
use omni_source::{
    MapBriefingConfig, MapConfigPresetId, MapReleaseConfig, MinimapAnnotation,
    MinimapAnnotationColor, MinimapCoordMode, MinimapOverview, MinimapStrokeKind, MinimapTheme,
    MinimapZoneOverlayKind, OVERVIEW_SIZE_PX, ReleaseStage, VTF_OVERVIEW_FLAGS,
    apply_map_config_preset, build_3d_skybox_shell, build_minimap_terrain_cache,
    bump_map_version_stage, compress_file_to_bz2, compute_minimap_overview,
    compute_minimap_overview_for_config, compute_playable_bounds_excluding_skybox,
    count_tunnel_cells, create_empires_starter_map, decode_vtf_rgba8, encode_bzip2,
    encode_vtf_72_bgr888_overview, is_point_in_3d_skybox, parse_vtf_header, render_map_cfg,
    render_minimap_for_config, render_minimap_from_cache, render_minimap_rgb,
    render_minimap_with_stats, sanitize_kv_text, sector_code_at_world, sector_grid_dims,
    write_atomic_release_bundle,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(tag: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("omni_paket_63a_{tag}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn verify_bz2_structure(compressed: &[u8], expected: &[u8]) {
    assert!(compressed.len() >= 14, "bzip2 stream shorter than 14 bytes");
    assert_eq!(&compressed[0..3], b"BZh", "missing BZh magic");
    assert!(
        (b'1'..=b'9').contains(&compressed[3]),
        "invalid bzip2 block-size digit"
    );
    if expected.is_empty() {
        assert_eq!(
            &compressed[4..],
            b"\x17\x72\x45\x38\x50\x90\x00\x00\x00\x00",
            "empty bzip2 EOS/CRC layout mismatch"
        );
    } else {
        assert_eq!(
            &compressed[4..10],
            b"\x31\x41\x59\x26\x53\x59",
            "missing bzip2 block header magic"
        );
    }
}

fn verify_bz2_with_python(compressed: &[u8], expected: &[u8]) {
    verify_bz2_structure(compressed, expected);
    let spawned = Command::new("python3")
        .args([
            "-c",
            "import bz2, sys; sys.stdout.buffer.write(bz2.decompress(sys.stdin.buffer.read()))",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(err) if cfg!(target_os = "windows") && err.kind() == std::io::ErrorKind::NotFound => {
            // Wine / minimal Windows runners may lack `python3`; structural checks above still run
            // while native Linux CI verifies full `python3` `bz2.decompress` byte parity.
            return;
        }
        Err(err) => panic!("spawn python3: {err}"),
    };
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(compressed)
        .expect("write compressed");
    let out = child.wait_with_output().expect("wait python3");
    assert!(
        out.status.success(),
        "python3 bz2.decompress failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, expected, "bzip2 round-trip byte mismatch");
}

#[test]
fn bzip2_matches_python_bz2_across_edge_and_multiblock_payloads() {
    let empty: Vec<u8> = Vec::new();
    let one = vec![0x42u8];
    let rep = vec![0xAAu8; 120_000];
    let alt = [0x55u8, 0xAAu8].repeat(60_000);
    let boundary_99900: Vec<u8> = (0..99_900).map(|i| (i * 31 % 251) as u8).collect();
    let text = b"Empires 2.39 FastDL test line!\nThe quick brown fox jumps over the lazy dog.\n"
        .repeat(400);

    // Deterministic xorshift64 pseudo-random binary (>200 KB -> multiple BZh1 blocks).
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut binary = Vec::with_capacity(230_000);
    for _ in 0..230_000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        binary.push((seed & 0xFF) as u8);
    }

    for (label, payload) in [
        ("empty", &empty),
        ("one_byte", &one),
        ("repeated_120k", &rep),
        ("alternating_120k", &alt),
        ("boundary_99900", &boundary_99900),
        ("text_30k", &text),
        ("binary_230k", &binary),
    ] {
        let compressed = encode_bzip2(payload);
        assert!(
            compressed.starts_with(b"BZh1"),
            "{label} missing BZh1 header"
        );
        if payload.is_empty() {
            // 4-byte header + 48-bit EOS magic + 32-bit zero CRC = 14 bytes.
            assert_eq!(compressed.len(), 14);
        }
        verify_bz2_with_python(&compressed, payload);
    }

    let tmp = make_temp_dir("bz2_file");
    let src = tmp.join("sample.bin");
    let dst = tmp.join("sample.bin.bz2");
    fs::write(&src, &text).expect("write src");
    let out_len = compress_file_to_bz2(&src, &dst).expect("compress file");
    let raw_bz2 = fs::read(&dst).expect("read bz2");
    assert_eq!(out_len, raw_bz2.len() as u64);
    verify_bz2_with_python(&raw_bz2, &text);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn overview_vtf_72_bgr888_roundtrips_1024_with_official_flags() {
    let mut rgb = vec![0u8; (OVERVIEW_SIZE_PX * OVERVIEW_SIZE_PX * 3) as usize];
    // Distinct corner pixels so BGR<->RGB swizzle and north-up layout are verified.
    rgb[0..3].copy_from_slice(&[240, 20, 40]);
    let br = ((OVERVIEW_SIZE_PX - 1) * OVERVIEW_SIZE_PX + (OVERVIEW_SIZE_PX - 1)) as usize * 3;
    rgb[br..br + 3].copy_from_slice(&[10, 180, 250]);

    let vtf = encode_vtf_72_bgr888_overview(OVERVIEW_SIZE_PX, OVERVIEW_SIZE_PX, &rgb)
        .expect("encode overview vtf");
    assert_eq!(vtf.len(), 80 + 1024 * 1024 * 3);
    assert_eq!(vtf.len(), 3_145_808);

    let hdr = parse_vtf_header(&vtf).expect("parse header");
    assert_eq!((hdr.version_major, hdr.version_minor), (7, 2));
    assert_eq!((hdr.width, hdr.height), (1024, 1024));
    assert_eq!(hdr.flags, VTF_OVERVIEW_FLAGS);
    assert_eq!(hdr.flags, 0x030C);
    assert_eq!(hdr.format, 3);
    assert_eq!(hdr.mipmap_count, 1);
    assert_eq!(hdr.depth, 1);

    let decoded = decode_vtf_rgba8(&vtf).expect("decode overview vtf");
    assert_eq!((decoded.width, decoded.height), (1024, 1024));
    assert_eq!(&decoded.rgba8[0..4], &[240, 20, 40, 255]);
    let br_rgba = ((OVERVIEW_SIZE_PX - 1) * OVERVIEW_SIZE_PX + (OVERVIEW_SIZE_PX - 1)) as usize * 4;
    assert_eq!(&decoded.rgba8[br_rgba..br_rgba + 4], &[10, 180, 250, 255]);
}

#[test]
fn tunnel_layer_detects_hollow_bunker_and_alters_pixels() {
    let mut map = create_empires_starter_map().expect("starter");
    let ov_empty = compute_minimap_overview(&map, "emp_tunnel_test_a1");
    assert_eq!(count_tunnel_cells(&map, &ov_empty), 0);

    // Add a hollow concrete bunker resting on floor z=0 with roof slab z=192..224.
    let bunker_parts = [
        (
            "bunker_roof",
            (-768.0, -768.0, 192.0),
            (768.0, 768.0, 224.0),
        ),
        ("bunker_w", (-768.0, -768.0, 0.0), (-704.0, 768.0, 192.0)),
        ("bunker_e", (704.0, -768.0, 0.0), (768.0, 768.0, 192.0)),
        ("bunker_s", (-704.0, -768.0, 0.0), (704.0, -704.0, 192.0)),
        ("bunker_n", (-704.0, 704.0, 0.0), (704.0, 768.0, 192.0)),
    ];
    for (id, (x0, y0, z0), (x1, y1, z1)) in bunker_parts {
        map.blocks.push(
            Block::from_aabb(
                id,
                DVec3::new(x0, y0, z0),
                DVec3::new(x1, y1, z1),
                "concrete/concretefloor001a",
            )
            .expect("block"),
        );
    }

    let ov = compute_minimap_overview(&map, "emp_tunnel_test_a1");
    let tunnels = count_tunnel_cells(&map, &ov);
    assert!(
        tunnels > 100,
        "expected hollow bunker tunnel cells, got {tunnels}"
    );

    let rgb_off = render_minimap_rgb(&map, &ov, 256, false, false);
    let rgb_on = render_minimap_rgb(&map, &ov, 256, true, false);
    assert_eq!(rgb_off.len(), 256 * 256 * 3);
    assert_ne!(
        rgb_off, rgb_on,
        "tunnel layer must alter rendered minimap pixels"
    );
}

#[test]
fn excludes_3d_skybox_chamber_from_minimap_bounds() {
    let mut map = create_empires_starter_map().expect("starter");
    let (base_bounds, base_excluded) = compute_playable_bounds_excluding_skybox(&map);
    assert_eq!(base_excluded, 0);
    let base_ov = compute_minimap_overview(&map, "emp_skybox_test_a1");

    let sky_origin = DVec3::new(12_000.0, 12_000.0, -4_000.0);
    map.entities.push(
        Entity::point("sky_cam", "sky_camera")
            .with_property("origin", "12000 12000 -4000")
            .with_property("scale", "16"),
    );
    let shell = build_3d_skybox_shell(sky_origin, 512.0, 64.0).expect("skybox shell");
    map.blocks.extend(shell);

    let (filtered_bounds, excluded) = compute_playable_bounds_excluding_skybox(&map);
    assert_eq!(excluded, 6);
    assert_eq!(filtered_bounds, base_bounds);

    let filtered_ov = compute_minimap_overview(&map, "emp_skybox_test_a1");
    assert_eq!(filtered_ov, base_ov);
    assert!(is_point_in_3d_skybox(&map, [12_000.0, 12_000.0, -4_000.0]));
    assert!(!is_point_in_3d_skybox(&map, [0.0, 0.0, 128.0]));
    let stats = render_minimap_with_stats(&map, &filtered_ov, 256, true, true);
    assert_eq!(stats.excluded_skybox_blocks, 6);
    assert_eq!(stats.size_px, 256);
}

#[test]
fn versions_config_briefing_and_atomic_release_bundle_end_to_end() {
    for (name, stage, exp) in [
        ("emp_canyon_a1", None, "emp_canyon_a2"),
        ("emp_canyon_a2", Some(ReleaseStage::Beta), "emp_canyon_b1"),
        ("emp_canyon_b1", Some(ReleaseStage::Rc), "emp_canyon_rc1"),
        ("emp_canyon_rc1", Some(ReleaseStage::Final), "emp_canyon"),
        ("emp_canyon_b1", Some(ReleaseStage::Beta), "emp_canyon_b2"),
    ] {
        assert_eq!(bump_map_version_stage(name, stage), exp);
    }

    let mut cfg = MapReleaseConfig {
        map_name: "emp_release_demo_a1".to_owned(),
        ..Default::default()
    };
    apply_map_config_preset(&mut cfg, MapConfigPresetId::QuickCommander);
    cfg.custom_cvars = "mp_timelimit 45\r\nsv_alltalk 1\x07\n".to_owned();
    cfg.briefing.nf_description = "Hold the \"north\"\nridge!".to_owned();
    cfg.briefing.imp_description = "Push across the bridge\r\nand secure mid.".to_owned();
    cfg.briefing.sector_override_px = Some(205);

    let cfg_txt = render_map_cfg(&cfg);
    assert!(!cfg_txt.contains('\r'));
    assert!(cfg_txt.contains("emp_sv_vote_commander_time 45"));
    assert!(cfg_txt.contains("emp_sv_vote_commander_limit 0.3"));
    assert!(cfg_txt.contains("emp_sv_research_multiplier 1.25"));
    assert!(cfg_txt.contains("mp_timelimit 45\n"));
    assert!(cfg_txt.contains("sv_alltalk 1\n"));
    assert!(!cfg_txt.contains('\x07'));

    assert_eq!(
        sanitize_kv_text("Hold \"A\"\r\nline 2\\ "),
        "Hold 'A' line 2"
    );

    let map = create_empires_starter_map().expect("starter");
    let ov = compute_minimap_overview_for_config(&map, &cfg);
    assert_eq!(ov.sector_width, 205);

    let tmp = make_temp_dir("bundle");
    let src_bsp = tmp.join("compiled_src.bsp");
    let bsp_payload = b"VBSP\x14\x00\x00\x00synthetic_bsp_data_".repeat(500);
    fs::write(&src_bsp, &bsp_payload).expect("write fake bsp");

    let out_root = tmp.join("release_out");
    let res = write_atomic_release_bundle(&map, &cfg, &out_root, Some(&src_bsp), true)
        .expect("release bundle");
    assert_eq!(res.map_name, "emp_release_demo_a1");
    assert_eq!(
        fs::metadata(&res.maps_vtf).expect("maps vtf").len(),
        3_145_808
    );
    assert_eq!(
        fs::metadata(&res.vgui_vtf).expect("vgui vtf").len(),
        3_145_808
    );
    assert!(
        fs::read_to_string(&res.maps_vmt)
            .expect("maps vmt")
            .contains("\"maps/emp_release_demo_a1\"")
    );
    assert!(
        fs::read_to_string(&res.vgui_vmt)
            .expect("vgui vmt")
            .contains("\"vgui/maps/emp_release_demo_a1\"")
    );
    let briefing_txt = fs::read_to_string(&res.resource_txt).expect("resource txt");
    assert!(briefing_txt.contains("Hold the 'north' ridge!"));
    assert!(briefing_txt.contains("Push across the bridge and secure mid."));
    assert!(briefing_txt.contains("\"sector_width\"\t\"205\""));
    assert!(
        fs::read_to_string(&res.map_cfg)
            .expect("map cfg")
            .contains("emp_sv_vote_commander_time 45")
    );
    let res_manifest = fs::read_to_string(&res.map_res).expect("map res");
    assert!(res_manifest.contains("materials/maps/emp_release_demo_a1.vtf"));
    assert!(res_manifest.contains("resource/maps/emp_release_demo_a1.txt"));

    let bsp_out = res.bsp_path.expect("bsp path");
    assert_eq!(fs::read(&bsp_out).expect("read bsp"), bsp_payload);
    let bz2_out = res.fastdl_bz2_path.expect("bz2 path");
    let bz2_raw = fs::read(&bz2_out).expect("read bz2");
    assert_eq!(res.fastdl_bz2_bytes, Some(bz2_raw.len() as u64));
    verify_bz2_with_python(&bz2_raw, &bsp_payload);

    // Missing compiled_bsp must fail before writing ANY partial bundle file.
    let missing_root = tmp.join("missing_bsp_out");
    let missing_bsp = tmp.join("does_not_exist.bsp");
    assert!(
        write_atomic_release_bundle(&map, &cfg, &missing_root, Some(&missing_bsp), true).is_err()
    );
    assert!(!missing_root.exists());

    // Reject path-traversal map names cleanly.
    let mut bad_cfg = cfg.clone();
    bad_cfg.map_name = "../escape".to_owned();
    assert!(write_atomic_release_bundle(&map, &bad_cfg, &out_root, None, false).is_err());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn empires_sector_coords_match_get_coords_convention() {
    let ov_for = |sw: u32| MinimapOverview {
        map_name: "emp_coords".to_owned(),
        pos_x: 0.0,
        pos_y: 0.0,
        scale: 16.0,
        min_bounds_x: -8192.0,
        min_bounds_y: 8192.0,
        max_bounds_x: 8192.0,
        max_bounds_y: -8192.0,
        sector_width: sw,
        sector_height: sw,
    };
    for (sw, dims, nw, ne, se) in [
        (256, (4, 4), "A4", "D4", "D1"),
        (205, (5, 5), "A5", "E5", "E1"),
        (171, (6, 6), "A6", "F6", "F1"),
    ] {
        let ov = ov_for(sw);
        assert_eq!(sector_grid_dims(&ov), dims);
        assert_eq!(sector_code_at_world(&ov, -8192.0, -8192.0), "A1");
        assert_eq!(sector_code_at_world(&ov, -8192.0, 8192.0), nw);
        assert_eq!(sector_code_at_world(&ov, 8192.0, 8192.0), ne);
        assert_eq!(sector_code_at_world(&ov, 8192.0, -8192.0), se);
    }
    assert_eq!(sector_code_at_world(&ov_for(205), 0.0, 0.0), "C3");
    assert_eq!(sector_code_at_world(&ov_for(205), f64::NAN, f64::NAN), "C3");
    assert_eq!(sector_code_at_world(&ov_for(205), f64::NAN, 8192.0), "C5");
}

#[test]
fn coord_modes_themes_contours_padding_and_legacy_toml_work() {
    let legacy = "nf_description=\"L\"\nnf_objective=\"W\"\nimp_description=\"L\"\n\
                  imp_objective=\"W\"\nmin_zoom=1.0\nmax_zoom=0.25\ntunnel_layer=true\n\
                  draw_sector_grid=true\n";
    let parsed: MapBriefingConfig = toml::from_str(legacy).expect("legacy briefing toml");
    assert_eq!(parsed.editor.coord_mode, MinimapCoordMode::AllCells);
    assert_eq!(parsed.editor.theme, MinimapTheme::EmpiresClassic);

    let mut map = create_empires_starter_map().expect("starter");
    for step in 0..10 {
        let inset = step as f64 * 128.0;
        let z_hi = (step + 1) as f64 * 32.0;
        map.blocks.push(
            Block::from_aabb(
                format!("terrace_{step}"),
                DVec3::new(-1600.0 + inset, -1600.0 + inset, 0.0),
                DVec3::new(1600.0 - inset, 1600.0 - inset, z_hi),
                "nature/grassfloor001a",
            )
            .expect("terrace"),
        );
    }
    let ov = compute_minimap_overview(&map, "emp_style_a1");
    let b_all = MapBriefingConfig::default();
    let mut b_hidden = b_all.clone();
    b_hidden.editor.coord_mode = MinimapCoordMode::Hidden;
    let mut b_perim = b_all.clone();
    b_perim.editor.coord_mode = MinimapCoordMode::PerimeterOnly;
    let all_px = render_minimap_for_config(&map, &ov, 512, &b_all).rgb8;
    let hid_px = render_minimap_for_config(&map, &ov, 512, &b_hidden).rgb8;
    let per_px = render_minimap_for_config(&map, &ov, 512, &b_perim).rgb8;
    let cache = build_minimap_terrain_cache(&map, &ov);
    assert_eq!(
        all_px,
        render_minimap_from_cache(&cache, &map, &ov, 512, &b_all).rgb8
    );
    let mut b_nogrid_coords = b_all.clone();
    b_nogrid_coords.draw_sector_grid = false;
    let mut b_nogrid_hidden = b_hidden.clone();
    b_nogrid_hidden.draw_sector_grid = false;
    assert_ne!(
        render_minimap_from_cache(&cache, &map, &ov, 512, &b_nogrid_coords).rgb8,
        render_minimap_from_cache(&cache, &map, &ov, 512, &b_nogrid_hidden).rgb8
    );
    assert_eq!(
        all_px,
        render_minimap_for_config(&map, &ov, 512, &b_all).rgb8
    );
    assert_ne!(all_px[..512 * 100 * 3], hid_px[..512 * 100 * 3]);
    assert_ne!(
        all_px[512 * 140 * 3..512 * 380 * 3],
        per_px[512 * 140 * 3..512 * 380 * 3]
    );

    let (mut b_dark, mut b_hc, mut b_nc) = (b_all.clone(), b_all.clone(), b_all.clone());
    b_dark.editor.theme = MinimapTheme::TacticalDark;
    b_hc.editor.theme = MinimapTheme::HighContrast;
    b_nc.editor.show_contours = false;
    assert_ne!(
        all_px,
        render_minimap_for_config(&map, &ov, 512, &b_dark).rgb8
    );
    assert_ne!(
        all_px,
        render_minimap_for_config(&map, &ov, 512, &b_hc).rgb8
    );
    assert_ne!(
        all_px,
        render_minimap_for_config(&map, &ov, 512, &b_nc).rgb8
    );

    let mut pad_cfg = MapReleaseConfig {
        map_name: "emp_pad_a1".to_owned(),
        ..Default::default()
    };
    pad_cfg.briefing.editor.bounds_padding_pct = 20.0;
    pad_cfg.briefing.editor.bounds_offset_x_hu = 512.0;
    let pad_ov = compute_minimap_overview_for_config(&map, &pad_cfg);
    assert!((pad_ov.scale / ov.scale - 1.2).abs() < 1e-4);
    assert!((pad_ov.pos_x - (ov.pos_x + 512.0)).abs() < 1e-4);
}

#[test]
fn annotations_bake_into_minimap_and_1024_release_vtf() {
    let map = create_empires_starter_map().expect("starter");
    let mut cfg = MapReleaseConfig {
        map_name: "emp_ann_demo_a1".to_owned(),
        ..Default::default()
    };
    cfg.briefing.editor.annotations = vec![
        MinimapAnnotation::ZoneRect {
            kind: MinimapZoneOverlayKind::Danger,
            min_xy: [-800.0, -800.0],
            max_xy: [-100.0, -100.0],
        },
        MinimapAnnotation::ZoneRect {
            kind: MinimapZoneOverlayKind::Objective,
            min_xy: [100.0, 100.0],
            max_xy: [800.0, 800.0],
        },
        MinimapAnnotation::Polyline {
            kind: MinimapStrokeKind::MainRoad,
            width_hu: 128.0,
            points_xy: vec![[-1200.0, -200.0], [0.0, 0.0], [1200.0, 200.0]],
        },
        MinimapAnnotation::Polyline {
            kind: MinimapStrokeKind::FlankRoute,
            width_hu: 72.0,
            points_xy: vec![[-900.0, 700.0], [0.0, 900.0], [900.0, 700.0]],
        },
        MinimapAnnotation::Polyline {
            kind: MinimapStrokeKind::TunnelPath,
            width_hu: 80.0,
            points_xy: vec![[-900.0, -700.0], [0.0, -850.0], [900.0, -700.0]],
        },
        MinimapAnnotation::Label {
            pos_xy: [0.0, 200.0],
            text: "SÜD_STRAßE (ÄÖÜ)".to_owned(),
            color: MinimapAnnotationColor::Gold,
            scale: 1.2,
        },
    ];
    let ov = compute_minimap_overview_for_config(&map, &cfg);
    let plain = render_minimap_for_config(&map, &ov, 512, &MapBriefingConfig::default()).rgb8;
    let annotated = render_minimap_for_config(&map, &ov, 512, &cfg.briefing).rgb8;
    assert_ne!(plain, annotated);
    // Dashed route starting at center heading east must leave pixels west of start untouched.
    let mut dash_cfg = MapBriefingConfig::default();
    dash_cfg
        .editor
        .annotations
        .push(MinimapAnnotation::Polyline {
            kind: MinimapStrokeKind::FlankRoute,
            width_hu: 96.0,
            points_xy: vec![[0.0, 0.0], [1024.0, 0.0]],
        });
    let dash_px = render_minimap_for_config(&map, &ov, 512, &dash_cfg).rgb8;
    let cx =
        (((0.0 - ov.min_bounds_x) / (ov.max_bounds_x - ov.min_bounds_x)) * 511.0).round() as usize;
    let cy =
        (((ov.min_bounds_y - 0.0) / (ov.min_bounds_y - ov.max_bounds_y)) * 511.0).round() as usize;
    let stub_i = (cy * 512 + (cx - 2)) * 3;
    assert_eq!(&plain[stub_i..stub_i + 3], &dash_px[stub_i..stub_i + 3]);
    assert_ne!(plain, dash_px);
    let tmp = make_temp_dir("annotated_bundle");
    let res = write_atomic_release_bundle(&map, &cfg, &tmp, None, false).expect("bundle");
    assert_eq!(fs::metadata(&res.maps_vtf).expect("vtf").len(), 3_145_808);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn biome_blend_alphas_and_world_props_render_distinctly() {
    let disp = |mat, a| {
        let mut m = create_empires_starter_map().unwrap();
        let lo = DVec3::new(-1024., -1024., 0.);
        let mut b = Block::from_aabb("d", lo, DVec3::new(1024., 1024., 64.), mat).unwrap();
        let p = [-1024., -1024., 64.];
        let g = DisplacementGrid::from_height_grid(2, p, 64., &[64.; 25], &[a; 25]).unwrap();
        b.faces
            .iter_mut()
            .find(|f| f.plane.normal.z > 0.9)
            .unwrap()
            .displacement = Some(Arc::new(g));
        m.blocks.push(b);
        m
    };
    let draw = |m: &omni_map::Map| {
        let mut c = MapBriefingConfig {
            draw_sector_grid: false,
            ..Default::default()
        };
        (c.editor.show_markers, c.editor.show_compass) = (false, false);
        c.editor.coord_mode = MinimapCoordMode::Hidden;
        render_minimap_for_config(m, &compute_minimap_overview(m, "b"), 128, &c).rgb8
    };
    let prop = |m: &mut omni_map::Map, k, o, v: &str| {
        let e = Entity::point(k, "prop_static").with_property("origin", o);
        m.entities.push(e.with_property("model", v));
    };
    let s = disp("COMMON/NATURE/BLEND_SAND_GRASS_001", 0.);
    let c0 = disp("omni_synth/canyon_sandstone_s77_v1", 0.);
    let c1 = disp("omni_synth/canyon_sandstone_s77_v1", 255.);
    let ms = disp("omni_synth/mesa_terracotta_s77_v1", 0.);
    let [ps, pc0, pc1, pm] = [&s, &c0, &c1, &ms].map(draw);
    let i = (64 * 128 + 64) * 3;
    for px in [&ps, &pc0, &pm] {
        assert!(px[i..i + 3].iter().max().unwrap() - px[i..i + 3].iter().min().unwrap() >= 8);
    }
    assert!(ps != pc0 && pc0 != pm && pc0 != pc1);
    let tree = "models/props_foliage/pine_tree01.mdl";
    let rock = "models/props_nature/rock_boulder01.mdl";
    let (mut wp, mut sky) = (c0.clone(), c0);
    prop(&mut wp, "t", "-300 0 64", tree);
    prop(&mut wp, "r", "300 0 64", rock);
    assert_ne!(pc0, draw(&wp));
    let sc = DVec3::new(12000., 12000., -4000.);
    let e = Entity::point("sc", "sky_camera").with_property("origin", "12000 12000 -4000");
    sky.entities.push(e.with_property("scale", "16"));
    sky.blocks
        .extend(build_3d_skybox_shell(sc, 512., 64.).unwrap());
    let sb = draw(&sky);
    prop(&mut sky, "st", "12000 12000 -4000", tree);
    assert_eq!(sb, draw(&sky));
}
