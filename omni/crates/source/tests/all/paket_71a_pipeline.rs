//! Phase 7 Paket 7.1a end-to-end integration tests:
//! 1. Real `../mapire-asset-forge/dist/*.mprefab` loading + deterministic roundtrip
//! 2. PBR & Valve 3-Basis `$ssbump` brush importer (`RGB(85,85,85)`, `VTF_FLAG_SSBUMP`, asymmetry)
//! 3. Blockout `.glb` export -> `load_glb_scene` roundtrip (`UCX_*`, anchor, `mapire_blockout_v1`)
//! 4. REAL `studiomdl++` compile (3-brush open-doorway bunker, concave rejection, 3 `.phy` hulls)
//! 5. REAL `vbsp++` + `vvis++` + `auto_pack_bsp` Blockout-Auto-VIS-Sealer pipeline

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_map::{
    Block, BlockoutSealerMode, Entity, ExplicitHullMesh, GlbCollisionMode, GlbScalePreset, Map,
    MprefabBoundsHu, MprefabCollisionMeta, MprefabManifest, MprefabScaleMeta,
    plan_blockout_replace, validate_glb_collision,
};
use omni_source::{
    AutoPakRequest, BrushBumpMode, BrushImageInput, GlbCompileRequest, ModelLibrary,
    NativeCompileProfile, PbrBrushImportRequest, VTF_FLAG_NORMAL, VTF_FLAG_SSBUMP, auto_pack_bsp,
    bake_valve_ssbump_rgb8, build_compile_steps, build_pbr_brush_material, compile_glb_to_mprefab,
    decode_vtf_rgba8, discover_compiler_toolchain, discover_empires_game_dir,
    discover_mprefab_library, discover_studiomdl, export_blockout_glb,
    extract_mprefab_to_asset_root, generate_posix_gameinfo, import_pbr_brush_material,
    inspect_glb_file, list_bsp_pakfile_names, load_glb_scene, load_mprefab_bundle,
    parse_mdl_header, parse_phy_hulls, parse_vtf_header, write_mprefab_bundle, write_vmf,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("omni_71a_{label}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&p).expect("mkdir temp");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn ppm_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    [format!("P6\n{w} {h}\n255\n").as_bytes(), rgb].concat()
}

fn aabb(id: &str, min: [f64; 3], max: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(min), DVec3::from_array(max), mat).expect(id)
}

fn bunker_blocks() -> Vec<Block> {
    const M: &str = "DEV/DEV_MEASUREWALL01A";
    vec![
        aabb("pier_l", [-192., -64., 0.], [-64., 64., 192.], M),
        aabb("pier_r", [64., -64., 0.], [192., 64., 192.], M),
        aabb("lintel", [-192., -64., 192.], [192., 64., 256.], M),
    ]
}

fn stage_gameinfo_with_extra(real_game_dir: &Path, stage_dir: &Path, asset_root: &Path) {
    let raw = fs::read_to_string(real_game_dir.join("gameinfo.txt")).expect("read gameinfo");
    let cg = fs::canonicalize(real_game_dir).unwrap_or_else(|_| real_game_dir.to_path_buf());
    let ca = fs::canonicalize(asset_root).unwrap_or_else(|_| asset_root.to_path_buf());
    let posix = generate_posix_gameinfo(&raw, &cg);
    let idx = posix.find("SearchPaths").expect("SearchPaths");
    let cut = posix[idx..].find('{').expect("{") + idx + 1;
    let out = format!(
        "{}\n\t\t\tgame\t\t\"{}\"{}",
        &posix[..cut],
        ca.display(),
        &posix[cut..]
    );
    fs::create_dir_all(stage_dir).expect("mkdir stage");
    fs::write(stage_dir.join("gameinfo.txt"), out).expect("write stage gameinfo");
}

#[test]
fn test1_loads_real_asset_forge_mprefabs_and_roundtrips_synthetic() {
    let tmp = TempDir::new("mprefab");
    let syn_path = tmp.0.join("synth_crate.mprefab");
    let mdl_rel = "models/mapire_custom/synth_crate/synth_crate.mdl";
    let mut game_files = BTreeMap::new();
    game_files.insert(mdl_rel.to_owned(), b"IDSTfake".to_vec());
    let manifest = MprefabManifest {
        schema_version: 1,
        asset_id: "synth_crate".to_owned(),
        kind: "prop".to_owned(),
        scale: MprefabScaleMeta::default(),
        bounds_hu: MprefabBoundsHu {
            min: [-32., -32., 0.],
            max: [32., 32., 64.],
            size: [64., 64., 64.],
        },
        ground_origin_hu: [0.; 3],
        model_path: mdl_rel.to_owned(),
        surfaceprop: "concrete".to_owned(),
        geometry: Default::default(),
        collision: MprefabCollisionMeta::default(),
        materials: Vec::new(),
        pak_files: vec![mdl_rel.to_owned()],
        vis_blockers: Vec::new(),
        zones: Vec::new(),
        preview: Some("preview.png".to_owned()),
        source_sha256: Some("abc123".to_owned()),
    };
    write_mprefab_bundle(&syn_path, &manifest, None, &game_files, Some(b"pngbytes")).unwrap();
    let loaded = load_mprefab_bundle(&syn_path).expect("load synth");
    assert_eq!(loaded.asset_id(), "synth_crate");
    assert_eq!(loaded.preview_png.as_deref(), Some(&b"pngbytes"[..]));
    assert_eq!(
        discover_mprefab_library(std::slice::from_ref(&tmp.0))[0].asset_id,
        "synth_crate"
    );

    let asset_root = tmp.0.join("custom_root");
    extract_mprefab_to_asset_root(&loaded, &asset_root).expect("extract");
    let mut mlib = ModelLibrary::empty();
    mlib.add_custom_root(asset_root.clone());
    assert_eq!(mlib.read_asset_bytes(mdl_rel).unwrap(), b"IDSTfake");
    // Swapping project custom roots drops the previous project's model cleanly.
    mlib.set_custom_roots(Vec::new());
    assert!(mlib.read_asset_bytes(mdl_rel).is_err());
    let mut mat_lib = omni_source::MaterialLibrary::from_sources(Vec::new(), Vec::new());
    let pbr_root = tmp.0.join("mat_root_a");
    fs::create_dir_all(pbr_root.join("materials/omni_pbr")).unwrap();
    fs::write(
        pbr_root.join("materials/omni_pbr/a.vmt"),
        b"\"LightmappedGeneric\" {}",
    )
    .unwrap();
    mat_lib.add_custom_root(pbr_root);
    assert!(mat_lib.has_asset("materials/omni_pbr/a.vmt"));
    mat_lib.set_custom_roots(Vec::new());
    assert!(!mat_lib.has_asset("materials/omni_pbr/a.vmt"));
    let mut bad_manifest = manifest;
    bad_manifest.preview = Some("../escape.png".to_owned());
    assert!(
        write_mprefab_bundle(
            &tmp.0.join("bad.mprefab"),
            &bad_manifest,
            None,
            &game_files,
            Some(b"x")
        )
        .is_err()
    );

    let dist = Path::new("../mapire-asset-forge/dist");
    for fname in ["arch_bunker_demo.mprefab", "be_fortress_portal_01.mprefab"] {
        let p = dist.join(fname);
        if p.is_file() {
            let real = load_mprefab_bundle(&p).unwrap_or_else(|e| panic!("{fname}: {e}"));
            assert!(real.preview_png.is_some(), "{fname} preview.png");
            assert!(!real.phy_hulls.is_empty(), "{fname} .phy hulls");
            let mdl = real.game_files.get(real.model_path()).expect("mdl");
            assert!(parse_mdl_header(mdl).expect("mdl hdr").is_static_prop);
        }
    }
}

#[test]
fn test2_pbr_brush_valve_ssbump_math_flags_and_slope_asymmetry() {
    let tmp = TempDir::new("ssbump");
    let albedo = ppm_rgb(32, 32, &vec![180u8; 32 * 32 * 3]);
    let mut req = PbrBrushImportRequest::new(
        "Test Concrete!",
        BrushImageInput {
            bytes: albedo.clone(),
            ext_hint: "ppm".to_owned(),
        },
    );
    req.height = Some(BrushImageInput {
        bytes: ppm_rgb(32, 32, &vec![128u8; 32 * 32 * 3]),
        ext_hint: "ppm".to_owned(),
    });
    req.bump_mode = BrushBumpMode::ValveSsbump;
    let res = import_pbr_brush_material(&tmp.0, &req).expect("import flat ssbump");
    assert_eq!(
        (res.slug.as_str(), res.written_paths.len()),
        ("test_concrete", 3)
    );
    assert!(res.vmt_text.contains("\"LightmappedGeneric\""));
    assert!(res.vmt_text.contains("\"$ssbump\" \"1\""));

    let ss_bytes = &res.files["materials/omni_pbr/test_concrete_ssbump.vtf"];
    let hdr = parse_vtf_header(ss_bytes).expect("hdr");
    assert_eq!(hdr.flags & VTF_FLAG_SSBUMP, VTF_FLAG_SSBUMP);
    assert_eq!(hdr.flags & VTF_FLAG_NORMAL, 0);
    let raw_flat = bake_valve_ssbump_rgb8(4, 4, &[[0.0, 0.0, 1.0]; 16], None, None, 2.5, 8, 8.0);
    assert_eq!(
        &raw_flat[0..3],
        &[85, 85, 85],
        "exact flat unoccluded $ssbump"
    );
    let dec = decode_vtf_rgba8(ss_bytes).expect("dec");
    let (r, g, b) = (dec.rgba8[0], dec.rgba8[1], dec.rgba8[2]);
    // DXT1 RGB565 quantizes 85 -> (82, 85, 82).
    assert!(
        (r, g, b) == (82, 85, 82),
        "expected DXT1-quantized RGB(82,85,82) for flat ssbump, got ({r},{g},{b})"
    );

    let mut ramp = vec![0u8; 32 * 32 * 3];
    for y in 0..32usize {
        for x in 0..32usize {
            let v = if x < 16 { x * 15 } else { (31 - x) * 15 } as u8;
            ramp[(y * 32 + x) * 3..(y * 32 + x) * 3 + 3].fill(v);
        }
    }
    let mut sreq = PbrBrushImportRequest::new(
        "ridge_test",
        BrushImageInput {
            bytes: albedo,
            ext_hint: "ppm".to_owned(),
        },
    );
    sreq.height = Some(BrushImageInput {
        bytes: ppm_rgb(32, 32, &ramp),
        ext_hint: "ppm".to_owned(),
    });
    sreq.bump_scale = 4.0;
    let sres = build_pbr_brush_material(&sreq).expect("slope");
    let sdec = decode_vtf_rgba8(&sres.files["materials/omni_pbr/ridge_test_ssbump.vtf"]).unwrap();
    let off = (16 * 32 + 6) * 4;
    let (sr, sg, sb) = (sdec.rgba8[off], sdec.rgba8[off + 1], sdec.rgba8[off + 2]);
    assert!(sr < sg && sr < sb, "expected R < G,B, got ({sr},{sg},{sb})");

    // ValveSsbump + roughness must emit dedicated DXT1 `_envmask.vtf` + `$envmapmask`, never `$basealphaenvmapmask`.
    let mut rreq = PbrBrushImportRequest::new(
        "rough_ssbump",
        BrushImageInput {
            bytes: ppm_rgb(32, 32, &vec![180u8; 32 * 32 * 3]),
            ext_hint: "ppm".to_owned(),
        },
    );
    rreq.roughness = Some(BrushImageInput {
        bytes: ppm_rgb(32, 32, &vec![64u8; 32 * 32 * 3]),
        ext_hint: "ppm".to_owned(),
    });
    let rres = build_pbr_brush_material(&rreq).expect("rough ssbump");
    assert!(rres.vmt_text.contains("\"$envmap\" \"env_cubemap\""));
    assert!(
        rres.vmt_text
            .contains("\"$envmapmask\" \"omni_pbr/rough_ssbump_envmask\"")
    );
    assert!(!rres.vmt_text.contains("$basealphaenvmapmask"));
    assert!(
        rres.files
            .contains_key("materials/omni_pbr/rough_ssbump_envmask.vtf")
    );
    let base_hdr = parse_vtf_header(&rres.files["materials/omni_pbr/rough_ssbump.vtf"]).unwrap();
    let mask_hdr =
        parse_vtf_header(&rres.files["materials/omni_pbr/rough_ssbump_envmask.vtf"]).unwrap();
    assert_eq!(
        (base_hdr.format, mask_hdr.format),
        (omni_source::dxt::FORMAT_DXT1, omni_source::dxt::FORMAT_DXT1)
    );
}

#[test]
fn test3_blockout_glb_export_load_roundtrip_and_ucx_hulls() {
    let tmp = TempDir::new("blockout_glb");
    let blocks = bunker_blocks();
    let refs: Vec<&Block> = blocks.iter().collect();
    let glb_path = tmp.0.join("bunker_frame.glb");
    let exp = export_blockout_glb(&refs, &glb_path, GlbScalePreset::Metric, true, true).unwrap();
    assert_eq!((exp.visual_node_count, exp.collision_hull_count), (3, 3));
    assert!(exp.sidecar_path.as_ref().is_some_and(|p| p.is_file()));

    let scene = load_glb_scene(&glb_path, GlbScalePreset::Metric).expect("load glb");
    assert_eq!(scene.collision_hulls.len(), 3);
    assert_eq!(
        scene.blockout_meta.as_ref().unwrap()["anchor_hu"],
        serde_json::json!(exp.anchor_hu)
    );
    let (vis_v, vis_i) = scene.merged_visual_mesh();
    let col = validate_glb_collision(
        &vis_v,
        &vis_i,
        &scene.collision_hulls,
        GlbCollisionMode::ExplicitHulls,
    )
    .expect("3 UCX hulls must validate");
    assert!(col.concave && col.solid_count == 3);
    assert!(exp.warnings.is_empty());

    // 33 blocks must emit 32 UCX_* hulls and a clear warning (no silent truncation).
    let many: Vec<Block> = (0..33)
        .map(|i| {
            let x = (i as f64) * 48.0;
            aabb(
                &format!("b_{i}"),
                [x, 0., 0.],
                [x + 32., 32., 32.],
                "DEV/DEV_MEASUREWALL01A",
            )
        })
        .collect();
    let many_refs: Vec<&Block> = many.iter().collect();
    let many_exp = export_blockout_glb(
        &many_refs,
        &tmp.0.join("many.glb"),
        GlbScalePreset::Metric,
        true,
        false,
    )
    .expect("export 33 blocks");
    assert_eq!(many_exp.collision_hull_count, 32);
    assert!(!many_exp.warnings.is_empty());
    assert!(many_exp.warnings[0].contains("1 block(s)"));
}

#[test]
fn test4_real_studiomdl_compiles_bunker_and_rejects_concave_ucx() {
    let Some(tc) = discover_studiomdl(None, None) else {
        eprintln!("skipping real studiomdl++ test (binary not found)");
        return;
    };
    let tmp = TempDir::new("studiomdl");
    let blocks = bunker_blocks();
    let refs: Vec<&Block> = blocks.iter().collect();
    let glb_path = tmp.0.join("bunker_arch.glb");
    export_blockout_glb(&refs, &glb_path, GlbScalePreset::Metric, true, false).unwrap();

    let (v, t) = (
        vec![
            [0., 0., 0.],
            [64., 0., 0.],
            [64., 32., 0.],
            [32., 32., 0.],
            [32., 64., 0.],
            [0., 64., 0.],
            [0., 0., 32.],
            [64., 0., 32.],
            [64., 32., 32.],
            [32., 32., 32.],
            [32., 64., 32.],
            [0., 64., 32.],
        ],
        vec![
            [0, 2, 1],
            [0, 3, 2],
            [0, 4, 3],
            [0, 5, 4],
            [6, 7, 8],
            [6, 8, 9],
            [6, 9, 10],
            [6, 10, 11],
            [0, 1, 7],
            [0, 7, 6],
            [1, 2, 8],
            [1, 8, 7],
            [2, 3, 9],
            [2, 9, 8],
            [3, 4, 10],
            [3, 10, 9],
            [4, 5, 11],
            [4, 11, 10],
            [5, 0, 6],
            [5, 6, 11],
        ],
    );
    let bad = ExplicitHullMesh {
        node_name: "UCX_concave".to_owned(),
        vertices_hu: v,
        triangles: t,
    };
    let err =
        validate_glb_collision(&[], &[], &[bad], GlbCollisionMode::ExplicitHulls).unwrap_err();
    assert_eq!(err.code, "GLB_COLLISION_CONCAVE_HULL");

    let insp = inspect_glb_file(
        &glb_path,
        Some("bunker_arch"),
        GlbScalePreset::Metric,
        GlbCollisionMode::ExplicitHulls,
    )
    .expect("inspect");
    assert!(insp.collision_ok(), "{:?}", insp.collision_error);

    let out_bundle = tmp.0.join("bunker_arch.mprefab");
    let mut req = GlbCompileRequest::new(glb_path, out_bundle);
    req.asset_id = Some("bunker_arch".to_owned());
    req.collision_mode = GlbCollisionMode::ExplicitHulls;
    req.studiomdl_dir = tc.executable.parent().map(Path::to_path_buf);

    let compiled = compile_glb_to_mprefab(&req).expect("real studiomdl++ compile");
    assert!(!compiled.cache_hit && compiled.bundle.preview_png.is_some());
    assert_eq!(compiled.bundle.phy_hulls.len(), 3);
    let mdl_hdr = parse_mdl_header(&compiled.bundle.game_files[&compiled.model_path]).unwrap();
    assert!(mdl_hdr.is_static_prop);
    // Verify `$origin 0 0 0 -90` preserves exact bunker footprint (X: ±192, Y: ±64, Z: 0..256).
    let sz_x = mdl_hdr.hull_max[0] - mdl_hdr.hull_min[0];
    let sz_y = mdl_hdr.hull_max[1] - mdl_hdr.hull_min[1];
    let sz_z = mdl_hdr.hull_max[2] - mdl_hdr.hull_min[2];
    assert!(
        (sz_x - 384.0).abs() < 2.0 && (sz_y - 128.0).abs() < 2.0 && (sz_z - 256.0).abs() < 2.0,
        "unexpected MDL bounds ({sz_x}, {sz_y}, {sz_z}) min={:?} max={:?}",
        mdl_hdr.hull_min,
        mdl_hdr.hull_max
    );
    let stem = compiled.model_path.strip_suffix(".mdl").unwrap();
    assert_eq!(
        parse_phy_hulls(&compiled.bundle.game_files[&format!("{stem}.phy")])
            .unwrap()
            .len(),
        3
    );
    for suf in [".vvd", ".dx90.vtx", ".phy"] {
        assert!(
            compiled
                .bundle
                .game_files
                .contains_key(&format!("{stem}{suf}"))
        );
    }
    let hit = compile_glb_to_mprefab(&req).expect("cached");
    assert!(hit.cache_hit && hit.cache_key == compiled.cache_key);
}

#[test]
fn test5_real_vbsp_vvis_autopak_blockout_vis_sealer() {
    let Some(game_dir) = discover_empires_game_dir() else {
        return;
    };
    let Some(tc_mdl) = discover_studiomdl(Some(&game_dir), None) else {
        return;
    };
    let Some(tc_bsp) = discover_compiler_toolchain(&game_dir) else {
        return;
    };
    if tc_bsp.vvis.is_none() {
        return;
    }

    let tmp = TempDir::new("vis_sealer_bsp");
    let blocks = bunker_blocks();
    let refs: Vec<&Block> = blocks.iter().collect();
    let glb_path = tmp.0.join("bunker_vis.glb");
    export_blockout_glb(&refs, &glb_path, GlbScalePreset::Metric, true, false).unwrap();

    let mut creq = GlbCompileRequest::new(glb_path, tmp.0.join("bunker_vis.mprefab"));
    creq.asset_id = Some("bunker_vis".to_owned());
    creq.collision_mode = GlbCollisionMode::ExplicitHulls;
    creq.studiomdl_dir = tc_mdl.executable.parent().map(Path::to_path_buf);
    let compiled = compile_glb_to_mprefab(&creq).expect("compile bunker_vis");
    let asset_root = tmp.0.join("asset_root");
    extract_mprefab_to_asset_root(&compiled.bundle, &asset_root).expect("extract");

    let mut map = Map::new();
    map.world_properties
        .insert("skyname".to_owned(), "sky_day01_01".to_owned());
    const S: &str = "DEV/DEV_MEASUREGENERIC01B";
    for (id, lo, hi) in [
        ("s_floor", [-528., -528., -16.], [528., 528., 0.]),
        ("s_ceil", [-528., -528., 384.], [528., 528., 400.]),
        ("s_w", [-528., -512., 0.], [-512., 512., 384.]),
        ("s_e", [512., -512., 0.], [528., 512., 384.]),
        ("s_s", [-512., -528., 0.], [512., -512., 384.]),
        ("s_n", [-512., 512., 0.], [512., 528., 384.]),
    ] {
        map.blocks.push(aabb(id, lo, hi, S));
    }
    map.blocks.extend(blocks);
    map.entities.push(
        Entity::point("light_1", "light")
            .with_property("origin", "0 -256 200")
            .with_property("_light", "255 255 255 200"),
    );

    let mut seq = 1u32;
    let plan = plan_blockout_replace(
        &map,
        &[
            "pier_l".to_owned(),
            "pier_r".to_owned(),
            "lintel".to_owned(),
        ],
        &compiled.bundle.manifest,
        compiled.bundle.source_sha256.as_deref(),
        BlockoutSealerMode::WorldspawnVisNodraw,
        16.0,
        0.0,
        1.0,
        &compiled.bundle_path.to_string_lossy(),
        "inst_1",
        || {
            let id = format!("sealer_{seq}");
            seq += 1;
            id
        },
    )
    .expect("plan_blockout_replace");
    assert_eq!(plan.sealer_blocks.len(), 3);
    map.blocks
        .retain(|b| !plan.removed_block_ids.contains(&b.id));
    map.blocks.extend(plan.sealer_blocks);
    map.entities.push(plan.placement.prop_entity);

    let vmf_path = tmp.0.join("bunker_vis_test.vmf");
    write_vmf(&map, &vmf_path).expect("write vmf");
    let stage_dir = tmp.0.join("stage_game");
    stage_gameinfo_with_extra(&game_dir, &stage_dir, &asset_root);
    let steps =
        build_compile_steps(&tc_bsp, &vmf_path, &stage_dir, NativeCompileProfile::Fast).unwrap();
    for step in steps.iter().take(2) {
        let mut cmd = Command::new(&step.program);
        cmd.args(&step.args).current_dir(&step.working_dir);
        for (k, v) in &step.env_overrides {
            cmd.env(k, v);
        }
        let out = cmd
            .output()
            .unwrap_or_else(|e| panic!("run {}: {e}", step.stage));
        let log = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "{} failed:\n{log}", step.stage);
        if step.stage == "vbsp" {
            assert!(!log.to_ascii_lowercase().contains("leaked"), "leak:\n{log}");
        }
    }

    let bsp_path = vmf_path.with_extension("bsp");
    let report = auto_pack_bsp(&AutoPakRequest {
        bsp_path: bsp_path.clone(),
        game_dir,
        search_roots: vec![asset_root],
        map_name: None,
    })
    .expect("auto_pack_bsp");
    assert!(report.missing.is_empty(), "missing: {:?}", report.missing);
    let names = list_bsp_pakfile_names(&fs::read(&bsp_path).unwrap()).unwrap();
    for suf in [".mdl", ".phy"] {
        assert!(
            names.contains(&format!("models/mapire_custom/bunker_vis/bunker_vis{suf}")),
            "{names:?}"
        );
    }
    assert!(names.iter().any(
        |n| n.starts_with("materials/models/mapire_custom/bunker_vis/") && n.ends_with(".vmt")
    ));
    assert!(names.iter().any(
        |n| n.starts_with("materials/models/mapire_custom/bunker_vis/") && n.ends_with(".vtf")
    ));
}
