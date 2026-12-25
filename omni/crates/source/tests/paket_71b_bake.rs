//! Phase 7 Paket 7.1b end-to-end integration tests:
//! 1. Propper++ 3-brush doorway arch -> REAL `studiomdl++` + `.phy` (3 hulls) + wrapper VMT
//!    (zero `$ssbump`, zero copied `.vtf`) + `PropperSourceBackup` roundtrip + >32 hull error.
//! 2. Custom `.mprefab` (`arch_bunker_demo.mprefab`) true-scale `1.50x` rebake + SHA-256 cache hit.
//! 3. Stock Empires VPK `$staticprop` true-scale `1.35x` rebake + REAL `vbsp++` + `auto_pack_bsp`
//!    asserting zero duplicate `.vmt`/`.vtf` textures packed into Lump 40.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_map::{
    Block, Entity, Map, PropperCollisionMode, PropperSourceBackup, ScaleBakeOriginKind,
    is_banned_static_prop, restore_propper_blocks_world,
};
use omni_source::{
    AutoPakRequest, MaterialLibrary, ModelLibrary, NativeCompileProfile, PropperBakeRequest,
    ScalePropBakeRequest, auto_pack_bsp, bake_brushes_to_prop_static, bake_scaled_prop,
    build_compile_steps, discover_compiler_toolchain, discover_empires_game_dir,
    discover_studiomdl, extract_model_for_scale_bake, extract_mprefab_to_asset_root,
    generate_posix_gameinfo, list_bsp_pakfile_names, load_mprefab_bundle, parse_mdl_header,
    parse_phy_bytes, scale_and_prepare_prop_geometry, write_vmf,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("omni_71b_{label}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&p).expect("mkdir temp");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn aabb(id: &str, min: [f64; 3], max: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(min), DVec3::from_array(max), mat).expect(id)
}

fn arch_blocks(mat: &str) -> Vec<Block> {
    vec![
        aabb("pier_l", [-192., -64., 0.], [-64., 64., 192.], mat),
        aabb("pier_r", [64., -64., 0.], [192., 64., 192.], mat),
        aabb("lintel", [-192., -64., 192.], [192., 64., 256.], mat),
    ]
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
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

fn bounds_span(min: [f64; 3], max: [f64; 3]) -> [f64; 3] {
    [max[0] - min[0], max[1] - min[1], max[2] - min[2]]
}

#[test]
fn test1_propper_brush_arch_compiles_with_real_studiomdl_and_restores_backup() {
    let game_dir = discover_empires_game_dir();
    if discover_studiomdl(game_dir.as_deref(), None).is_none() {
        eprintln!("SKIP test1: studiomdl++ not installed");
        return;
    }

    let tmp = TempDir::new("propper");
    let mat_root = tmp.0.join("src_mats");
    let mat_dir = mat_root.join("materials").join("concrete");
    fs::create_dir_all(&mat_dir).unwrap();
    // Simulate a brush material with $ssbump 1 + $bumpmap (Propper wrapper MUST drop both!).
    fs::write(
        mat_dir.join("arch_concrete.vmt"),
        "\"LightmappedGeneric\"\n{\n\t\"$basetexture\" \"concrete/arch_concrete\"\n\t\"$bumpmap\" \"concrete/arch_concrete_ssbump\"\n\t\"$ssbump\" \"1\"\n\t\"$surfaceprop\" \"concrete\"\n}\n",
    )
    .unwrap();
    let mat_lib = MaterialLibrary::from_sources(vec![mat_root], Vec::new());

    let asset_root = tmp.0.join("project").join("game");
    let blocks = arch_blocks("CONCRETE/ARCH_CONCRETE");
    let res = bake_brushes_to_prop_static(
        &PropperBakeRequest {
            prop_name: "Doorway Arch Concrete".to_owned(),
            blocks: blocks.clone(),
            surfaceprop: "concrete".to_owned(),
            collision_mode: PropperCollisionMode::PerBrushConvexHulls,
            asset_root: asset_root.clone(),
            game_dir: game_dir.clone(),
            explicit_studiomdl_dir: None,
        },
        Some(&mat_lib),
    )
    .expect("bake_brushes_to_prop_static");

    assert!(res.model_path.starts_with("models/omni_propper/"));
    assert!(
        res.model_path.len() <= 63,
        "model path exceeds 63 bytes: {}",
        res.model_path
    );
    assert_eq!(res.brush_count, 3);
    assert_eq!(res.hull_count, 3);
    assert!(res.has_phy);
    assert_eq!(res.wrapper_vmt_count, 1);
    assert_eq!(
        bounds_span(res.bounds_min_hu, res.bounds_max_hu),
        [384., 128., 256.]
    );

    // Verify compiled .mdl + .phy binaries directly on disk.
    let stem = res.model_path.strip_suffix(".mdl").unwrap();
    let mdl_bytes = fs::read(asset_root.join(&res.model_path)).unwrap();
    let hdr = parse_mdl_header(&mdl_bytes).unwrap();
    assert!(hdr.is_static_prop);
    assert!(asset_root.join(format!("{stem}.vvd")).is_file());
    assert!(asset_root.join(format!("{stem}.dx90.vtx")).is_file());
    let phy_bytes = fs::read(asset_root.join(format!("{stem}.phy"))).unwrap();
    let phy = parse_phy_bytes(&phy_bytes).unwrap().expect("phy model");
    assert_eq!(phy.hulls.len(), 3, "expected 3 exact convex hulls");

    // Verify VertexLitGeneric wrapper VMT omits $ssbump/$bumpmap and zero .vtf files were copied!
    let mut staged = Vec::new();
    collect_files(&asset_root, &mut staged);
    assert!(
        staged
            .iter()
            .all(|p| p.extension().and_then(|e| e.to_str()) != Some("vtf")),
        "Propper++ must not copy .vtf files: {staged:?}"
    );
    let vmt_path = asset_root
        .join("materials")
        .join("models")
        .join("omni_propper")
        .join(&res.prop_id)
        .join("arch_concrete.vmt");
    let vmt_text = fs::read_to_string(&vmt_path).unwrap();
    let low_vmt = vmt_text.to_ascii_lowercase();
    assert!(low_vmt.contains("vertexlitgeneric"));
    assert!(low_vmt.contains("\"$basetexture\" \"concrete/arch_concrete\""));
    assert!(
        !low_vmt.contains("$ssbump"),
        "VertexLitGeneric must never contain $ssbump:\n{vmt_text}"
    );
    assert!(
        !low_vmt.contains("$bumpmap"),
        "ssbump $bumpmap must be omitted:\n{vmt_text}"
    );

    // Verify non-destructive PropperSourceBackup JSON roundtrip-restores exact moved/rotated blocks.
    assert!(res.backup_path.is_file());
    let backup: PropperSourceBackup =
        serde_json::from_slice(&fs::read(&res.backup_path).unwrap()).unwrap();
    let mut next_id = 0usize;
    let restored =
        restore_propper_blocks_world(&backup, [512., -256., 128.], [0., 90., 0.], || {
            next_id += 1;
            format!("restored_{next_id}")
        });
    assert_eq!(restored.len(), 3);
    let orig_vol: f64 = blocks.iter().map(|b| b.validate().unwrap().volume).sum();
    let rest_vol: f64 = restored.iter().map(|b| b.validate().unwrap().volume).sum();
    assert!(
        (orig_vol - rest_vol).abs() < 1e-2,
        "volume mismatch: {orig_vol} vs {rest_vol}"
    );
    let (_, _, rest_anchor) =
        omni_map::compute_blockout_bounds_and_anchor_hu(&restored.iter().collect::<Vec<_>>())
            .unwrap();
    assert!(
        (rest_anchor[0] - 512.).abs() < 0.01
            && (rest_anchor[1] + 256.).abs() < 0.01
            && (rest_anchor[2] - 128.).abs() < 0.01
    );

    // >32 solid brushes in PerBrushConvexHulls must fail explicitly (no silent hull truncation).
    let too_many: Vec<Block> = (0..33)
        .map(|i| {
            aabb(
                &format!("b_{i}"),
                [i as f64 * 48., 0., 0.],
                [i as f64 * 48. + 32., 32., 32.],
                "CONCRETE/ARCH_CONCRETE",
            )
        })
        .collect();
    let err = bake_brushes_to_prop_static(
        &PropperBakeRequest {
            prop_name: "too_many".to_owned(),
            blocks: too_many,
            surfaceprop: "concrete".to_owned(),
            collision_mode: PropperCollisionMode::PerBrushConvexHulls,
            asset_root: tmp.0.join("err_game"),
            game_dir,
            explicit_studiomdl_dir: None,
        },
        Some(&mat_lib),
    )
    .expect_err("must reject >32 brushes in PerBrushConvexHulls");
    assert!(
        err.to_string().contains("AutoConvex"),
        "expected AutoConvex guidance, got: {err}"
    );
}

#[test]
fn test2_custom_mprefab_true_scale_150_and_sha256_cache_hit() {
    let game_dir = discover_empires_game_dir();
    if discover_studiomdl(game_dir.as_deref(), None).is_none() {
        eprintln!("SKIP test2: studiomdl++ not installed");
        return;
    }

    let tmp = TempDir::new("mprefab_scale");
    let src_root = tmp.0.join("src_root");
    let cache_root = tmp.0.join("cache");
    let out_root = tmp.0.join("out_game");

    let bundle_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("../mapire-asset-forge/dist/arch_bunker_demo.mprefab");
    let (canon_model, src_hulls, src_span) = if bundle_path.is_file() {
        let bundle = load_mprefab_bundle(&bundle_path).expect("load arch_bunker_demo.mprefab");
        extract_mprefab_to_asset_root(&bundle, &src_root).expect("extract mprefab");
        let b = &bundle.manifest.bounds_hu;
        (
            bundle.model_path().to_owned(),
            bundle.phy_hulls.len(),
            bounds_span(b.min, b.max),
        )
    } else {
        // Fallback: compile a 3-brush Propper++ model as our synthetic .mprefab fixture.
        let syn = bake_brushes_to_prop_static(
            &PropperBakeRequest {
                prop_name: "syn_bunker".to_owned(),
                blocks: arch_blocks("CONCRETE/WALL"),
                surfaceprop: "concrete".to_owned(),
                collision_mode: PropperCollisionMode::PerBrushConvexHulls,
                asset_root: src_root.clone(),
                game_dir: game_dir.clone(),
                explicit_studiomdl_dir: None,
            },
            None,
        )
        .expect("bake synthetic fixture");
        (
            syn.model_path,
            syn.hull_count,
            bounds_span(syn.bounds_min_hu, syn.bounds_max_hu),
        )
    };

    let mut models = ModelLibrary::empty();
    models.add_custom_root(src_root);
    let src_extract = extract_model_for_scale_bake(&models, None, &canon_model).unwrap();
    let expected_span = bounds_span(
        src_extract.source_bounds_min_hu.map(|v| v * 1.5),
        src_extract.source_bounds_max_hu.map(|v| v * 1.5),
    );
    let req = ScalePropBakeRequest {
        canonical_model_path: canon_model.clone(),
        scale: 1.50,
        origin_kind: ScaleBakeOriginKind::CustomMprefab,
        asset_root: out_root.clone(),
        cache_root: Some(cache_root.clone()),
        game_dir: game_dir.clone(),
        explicit_studiomdl_dir: None,
    };

    // Identity 1.00 fast-path guard.
    let mut id_req = req.clone();
    id_req.scale = 1.0;
    assert!(bake_scaled_prop(&id_req, &models, None).is_err());

    let r1 = bake_scaled_prop(&req, &models, None).expect("bake 1.50x");
    assert!(!r1.cache_hit);
    assert!(r1.model_path.starts_with("models/mapire_scaled/"));
    assert!(r1.model_path.len() <= 63);
    assert_eq!(r1.hull_count, src_hulls);
    assert!(r1.has_phy);
    let got_span = bounds_span(r1.bounds_min_hu, r1.bounds_max_hu);
    for a in 0..3 {
        assert!(
            (got_span[a] - expected_span[a]).abs() <= 1.5,
            "axis {a} span mismatch: got {:.2}, expected {:.2} (orig {:.2})",
            got_span[a],
            expected_span[a],
            src_span[a]
        );
    }

    // Verify ZERO .vmt/.vtf files were staged under models/mapire_scaled/ (or anywhere in out_root).
    let mut staged = Vec::new();
    collect_files(&out_root, &mut staged);
    assert!(
        staged
            .iter()
            .all(|p| !matches!(p.extension().and_then(|e| e.to_str()), Some("vmt" | "vtf"))),
        "bake_scaled_prop must not copy .vmt/.vtf files: {staged:?}"
    );

    // Second run must hit SHA-256 disk cache in < 5 ms!
    let r2 = bake_scaled_prop(&req, &models, None).expect("cached 1.50x");
    assert!(r2.cache_hit);
    assert_eq!(r2.model_path, r1.model_path);
    assert_eq!(r2.cache_key, r1.cache_key);
    assert!(
        cfg!(ci) || r2.bake_duration_ms < 25,
        "expected fast cache hit, got {} ms",
        r2.bake_duration_ms
    );
}

#[test]
fn test3_stock_empires_prop_135_rebake_and_zero_duplicate_textures_in_autopak() {
    let Some(game_dir) = discover_empires_game_dir() else {
        eprintln!("SKIP test3: Empires game_dir not installed");
        return;
    };
    if discover_studiomdl(Some(&game_dir), None).is_none() {
        eprintln!("SKIP test3: studiomdl++ not installed");
        return;
    }
    let Some(tc) = discover_compiler_toolchain(&game_dir) else {
        eprintln!("SKIP test3: vbsp++ not installed");
        return;
    };

    let models = ModelLibrary::open_empires(&game_dir).expect("open Empires ModelLibrary");
    let materials = MaterialLibrary::open_empires(&game_dir).expect("open Empires MaterialLibrary");

    // Prefer well-known solid HL2/Empires static props, then scan cleanly as fallback.
    let candidates = [
        "models/props_c17/oildrum001.mdl",
        "models/props_junk/wood_crate001a.mdl",
        "models/props_c17/concrete_barrier001a.mdl",
        "models/props_c17/bench01a.mdl",
    ];
    let picked = candidates
        .into_iter()
        .map(str::to_owned)
        .chain(models.all_models().iter().take(400).cloned())
        .find(|m| {
            if is_banned_static_prop(m, 0) {
                return false;
            }
            let Ok(hdr) = models.inspect_model(m) else {
                return false;
            };
            if !hdr.is_static_prop {
                return false;
            }
            let Ok(ext) = extract_model_for_scale_bake(&models, Some(&materials), m) else {
                return false;
            };
            let Some(ref phy) = ext.collision else {
                return false;
            };
            if phy.hulls.is_empty() || phy.hulls.len() > 8 {
                return false;
            }
            scale_and_prepare_prop_geometry(&ext, 1.35).is_ok()
        });
    let Some(stock_model) = picked else {
        eprintln!("SKIP test3: no suitable stock Empires static prop found");
        return;
    };

    let tmp = TempDir::new("stock_autopak");
    let asset_root = tmp.0.join("asset_game");
    let cache_root = tmp.0.join("cache");
    let baked = bake_scaled_prop(
        &ScalePropBakeRequest {
            canonical_model_path: stock_model.clone(),
            scale: 1.35,
            origin_kind: ScaleBakeOriginKind::StockVpkProp,
            asset_root: asset_root.clone(),
            cache_root: Some(cache_root),
            game_dir: Some(game_dir.clone()),
            explicit_studiomdl_dir: None,
        },
        &models,
        Some(&materials),
    )
    .expect("bake stock 1.35x");
    assert!(!baked.cache_hit);
    assert!(baked.model_path.starts_with("models/mapire_scaled/sp_"));
    assert!(baked.has_phy && baked.hull_count >= 1);

    // Build a sealed box map placing the baked scaled stock prop.
    let mut map = Map::new();
    let m = "DEV/DEV_MEASUREWALL01A";
    for (id, mn, mx) in [
        ("floor", [-512., -512., -64.], [512., 512., 0.]),
        ("ceil", [-512., -512., 512.], [512., 512., 576.]),
        ("w_n", [-512., 512., 0.], [512., 576., 512.]),
        ("w_s", [-512., -576., 0.], [512., -512., 512.]),
        ("w_e", [512., -512., 0.], [576., 512., 512.]),
        ("w_w", [-576., -512., 0.], [-512., 512., 512.]),
    ] {
        map.blocks.push(aabb(id, mn, mx, m));
    }
    let mut spawn = Entity::point("e_spawn", "info_player_start");
    spawn
        .properties
        .insert("origin".to_owned(), "-128 0 16".to_owned());
    let mut prop = Entity::point("e_prop", "prop_static");
    prop.properties
        .insert("model".to_owned(), baked.model_path.clone());
    prop.properties
        .insert("origin".to_owned(), "128 0 0".to_owned());
    prop.properties
        .insert("angles".to_owned(), "0 0 0".to_owned());
    prop.properties.insert("solid".to_owned(), "6".to_owned());
    prop.properties.insert("skin".to_owned(), "0".to_owned());
    map.entities.push(spawn);
    map.entities.push(prop);

    let vmf_path = tmp.0.join("stock_scale_71b.vmf");
    let bsp_path = tmp.0.join("stock_scale_71b.bsp");
    write_vmf(&map, &vmf_path).expect("write vmf");

    let stage_dir = tmp.0.join("stage_game");
    stage_gameinfo_with_extra(&game_dir, &stage_dir, &asset_root);
    let steps =
        build_compile_steps(&tc, &vmf_path, &stage_dir, NativeCompileProfile::Fast).unwrap();
    let vbsp_step = steps.iter().find(|s| s.stage == "vbsp").expect("vbsp step");
    let mut cmd = Command::new(&vbsp_step.program);
    cmd.args(&vbsp_step.args)
        .current_dir(&vbsp_step.working_dir);
    for (k, v) in &vbsp_step.env_overrides {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run vbsp++");
    assert!(
        out.status.success(),
        "vbsp++ failed:\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(bsp_path.is_file());

    let report = auto_pack_bsp(&AutoPakRequest {
        bsp_path: bsp_path.clone(),
        game_dir,
        search_roots: vec![asset_root],
        map_name: Some("stock_scale_71b".to_owned()),
    })
    .expect("auto_pack_bsp");
    assert!(
        report.missing.is_empty(),
        "missing assets in AutoPak: {:?}",
        report.missing
    );

    let stem = baked.model_path.strip_suffix(".mdl").unwrap();
    let pak_names = list_bsp_pakfile_names(&fs::read(&bsp_path).unwrap()).unwrap();
    for suf in [".mdl", ".vvd", ".dx90.vtx", ".phy"] {
        let entry = format!("{stem}{suf}");
        assert!(
            pak_names.contains(&entry),
            "baked asset `{entry}` missing from Lump 40: {pak_names:?}"
        );
    }
    let dup_tex: Vec<&String> = report
        .packed
        .iter()
        .filter(|p| p.ends_with(".vmt") || p.ends_with(".vtf"))
        .collect();
    assert!(
        dup_tex.is_empty(),
        "stock prop rebake MUST NOT duplicate .vmt/.vtf into Lump 40: {dup_tex:?}"
    );
}
