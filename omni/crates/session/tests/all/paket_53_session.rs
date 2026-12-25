//! Paket 5.3 integration tests: roads, prop dressing, water volumes, cubemap auto-fix,
//! command docs, VMF side-ID roundtrip, undo/redo, and live VBSP seal validation.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs};

use glam::DVec2;
use omni_session::{
    BiomeDressingKind, BlockSpec, Command, DEFAULT_WATER_MATERIAL, DescribeKind, Entity,
    MAX_TANK_ROAD_GRADE_DEG, PositionSpec, PropSpraySpec, RoadBenchSpec, SculptBrushKind,
    SculptStrokeSpec, Session, SuggestedFix, WaterVolumeSpec, analyze_water_ford_depths_in_map,
    canonical_map_hash, describe_topic, is_foliage_model, is_water_material,
    sample_displacement_height_and_normal_at,
};
use omni_source::{VbspCheckOptions, VbspError, check_vmf_seal};

const NODRAW: &str = "TOOLS/TOOLSNODRAW";
const SKYBOX: &str = "TOOLS/TOOLSSKYBOX";
const CLEAN_CODES: &[&str] = &[
    "water_missing_cubemap_binding",
    "water_non_top_faces_not_nodraw",
    "road_grade_exceeds_tank_limit",
];
const CMDS_53: &[&str] = &[
    "grade_road_spline",
    "spray_props",
    "apply_batch_prop_fades",
    "dress_base_area",
    "create_water_volume",
    "bind_water_cubemaps",
];

static TMP_ID: AtomicU64 = AtomicU64::new(0);
struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = env::temp_dir().join(format!(
            "omni_53_{tag}_{}_{}",
            std::process::id(),
            TMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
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

fn add_disp_grid(sess: &mut Session, z_top: f64, dz: f64, mat: &str) {
    let (mut cmds, mut targets) = (Vec::new(), Vec::new());
    for (gx, gy) in (0..4).flat_map(|y| (0..4).map(move |x| (x, y))) {
        let name = format!("t_{gx}_{gy}");
        let origin = PositionSpec::absolute(
            -1024.0 + gx as f64 * 512.0,
            -1024.0 + gy as f64 * 512.0,
            z_top - dz,
        );
        let shape = BlockSpec::Box {
            origin,
            size: [512.0, 512.0, dz],
            material: Some(mat.into()),
        };
        cmds.push(Command::Block {
            name: Some(name.clone()),
            shape,
        });
        targets.push(name);
    }
    cmds.push(Command::CreateDisplacement {
        targets,
        face_indices: vec![],
        power: 3,
    });
    sess.apply(&cmds).expect("build 4x4 power-3 grid");
}

fn sculpt(brush: SculptBrushKind, p: [f64; 3], radius_hu: f64, strength_hu: f64) -> Command {
    Command::SculptDisplacement {
        stroke: SculptStrokeSpec {
            brush,
            samples: vec![p],
            radius_hu,
            strength_hu,
            falloff: 0.5,
            target_z: None,
            target_ids: vec![],
            brush_normal: None,
            target_alpha: None,
            biome_slope_deg: None,
        },
        auto_stitch: true,
        reground_entities: true,
    }
}

fn kv<'a>(e: &'a Entity, k: &str) -> &'a str {
    e.properties.get(k).map_or("", String::as_str)
}
fn sids(raw: &str) -> BTreeSet<u64> {
    raw.split_whitespace()
        .filter_map(|t| t.parse().ok())
        .collect()
}
fn has_code(s: &Session, c: &str) -> bool {
    s.run_checks().findings.iter().any(|f| f.code == c)
}
fn assert_clean(s: &Session) {
    for c in CLEAN_CODES {
        assert!(!has_code(s, c), "unexpected {c}");
    }
}
fn disp_sids(s: &Session) -> BTreeSet<u64> {
    s.map()
        .blocks
        .iter()
        .flat_map(|b| &b.faces)
        .filter(|f| f.displacement.is_some())
        .filter_map(|f| f.vmf_side_id)
        .collect()
}
fn ov_sids(s: &Session) -> BTreeSet<u64> {
    s.map()
        .entities
        .iter()
        .filter(|e| e.classname == "info_overlay")
        .flat_map(|e| sids(kv(e, "sides")))
        .collect()
}
fn has_cubemap(s: &Session, sid: u64) -> bool {
    s.map()
        .entities
        .iter()
        .any(|e| e.classname == "env_cubemap" && sids(kv(e, "sides")).contains(&sid))
}

fn water_top_sid(s: &Session) -> u64 {
    let wb = s
        .map()
        .blocks
        .iter()
        .find(|b| b.faces.iter().any(|f| is_water_material(&f.material)))
        .expect("water block");
    let nd = wb
        .faces
        .iter()
        .filter(|f| f.plane.normal.z <= 0.9 && f.material.eq_ignore_ascii_case(NODRAW))
        .count();
    assert_eq!(nd, 5, "water block must have 5 TOOLS/TOOLSNODRAW faces");
    wb.faces
        .iter()
        .find(|f| is_water_material(&f.material) && f.plane.normal.z > 0.9)
        .and_then(|f| f.vmf_side_id)
        .expect("top sid")
}

fn road_spec() -> RoadBenchSpec {
    RoadBenchSpec {
        control_points: vec![
            [-896.0, 256.0],
            [-256.0, 256.0],
            [256.0, 256.0],
            [896.0, 256.0],
        ],
        ..Default::default()
    }
}

fn water_spec(name: &str, water_z: f64, bottom_z: f64, bind_cubemaps: bool) -> WaterVolumeSpec {
    WaterVolumeSpec {
        name: Some(name.into()),
        min_xy: [-512.0, -896.0],
        max_xy: [512.0, -256.0],
        water_z,
        bottom_z,
        water_material: DEFAULT_WATER_MATERIAL.into(),
        blend_shoreline_alpha: true,
        emit_shoreline_overlays: true,
        bind_cubemaps,
    }
}

fn pt(name: &str, cls: &str, pos: [f64; 3], props: &[(&str, &str)]) -> Command {
    let properties: BTreeMap<_, _> = props.iter().map(|&(k, v)| (k.into(), v.into())).collect();
    Command::Object {
        name: Some(name.into()),
        classname: cls.into(),
        origin: Some(PositionSpec::absolute(pos[0], pos[1], pos[2])),
        properties,
        blocks: vec![],
        block_ids: vec![],
        connections: vec![],
    }
}

#[test]
fn paket_53_full_pipeline_vmf_cubemap_roundtrip_and_undo() {
    let mut sess = Session::new_in_memory();
    let mat = sess
        .assets()
        .list_blend_materials("", 1)
        .into_iter()
        .next()
        .unwrap_or_else(|| "DEV/DEV_MEASUREGENERIC01B".into());
    add_disp_grid(&mut sess, 64.0, 64.0, &mat);
    sess.apply(&[
        sculpt(SculptBrushKind::Raise, [0.0, 256.0, 64.0], 320.0, 96.0),
        sculpt(SculptBrushKind::Lower, [0.0, -576.0, 64.0], 448.0, 128.0),
    ])
    .expect("sculpt ridge and basin");

    // 1. Track-bench road grading
    sess.apply(&[Command::GradeRoadSpline { spec: road_spec() }])
        .expect("grade road");
    let (mut prev_z, mut max_l, mut max_c) = (None::<f64>, 0.0_f64, 0.0_f64);
    for xi in (-832..=832).step_by(64) {
        let h = |y| {
            sample_displacement_height_and_normal_at(&sess.map().blocks, xi as f64, y, None)
                .unwrap()
                .0
        };
        let (zc, zl, zr) = (h(256.0), h(112.0), h(400.0));
        if let Some(pz) = prev_z {
            max_l = max_l.max(DVec2::new(64.0, (zc - pz).abs()).to_angle().to_degrees());
        }
        prev_z = Some(zc);
        max_c = max_c.max(DVec2::new(288.0, (zr - zl).abs()).to_angle().to_degrees());
    }
    assert!(
        max_l <= MAX_TANK_ROAD_GRADE_DEG && max_c <= 2.5,
        "{max_l}/{max_c}"
    );
    let r_ovs = ov_sids(&sess);
    assert!(!r_ovs.is_empty() && r_ovs.is_subset(&disp_sids(&sess)));
    assert!(!has_code(&sess, "road_grade_exceeds_tank_limit"));

    // 2. Prop spray, base dressing, and batch snap/fade pass
    let sp = PropSpraySpec {
        center: [-512.0, 768.0],
        radius_hu: 320.0,
        spacing_hu: 128.0,
        biome: BiomeDressingKind::Alpine,
        max_props: 12,
        ..Default::default()
    };
    let dress = Command::DressBaseArea {
        center_xy: Some([512.0, 768.0]),
        seed: 53,
    };
    let fade = Command::ApplyBatchPropFades {
        targets: vec![],
        snap_to_terrain: true,
        align_to_normal: true,
        apply_four_tier_fades: true,
    };
    sess.apply(&[Command::SprayProps { spec: sp }, dress, fade])
        .unwrap();
    let props: Vec<_> = sess
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "prop_static")
        .collect();
    assert!(props.len() >= 8);
    for p in props {
        let (m, low) = (kv(p, "model"), kv(p, "model").to_ascii_lowercase());
        assert!(!low.contains("lighttree04") && !low.contains("palms/palm0"));
        assert!(!(low.contains("rockcliff_cluster") && kv(p, "skin") == "0"));
        if is_foliage_model(m) {
            assert_eq!(kv(p, "disableselfshadowing"), "1", "model={m}");
            assert_eq!(kv(p, "ignorenormals"), "1", "model={m}");
        }
        let (lo, hi): (f64, f64) = (
            kv(p, "fademindist").parse().unwrap(),
            kv(p, "fademaxdist").parse().unwrap(),
        );
        if low.contains("rockcliff_cluster") {
            assert_eq!((lo, hi), (-1.0, 0.0), "bad silhouette fade on {m}");
        } else {
            assert!(lo > 0.0 && hi > lo, "bad fades {lo}/{hi} on {m}");
        }
    }

    // 3. Water volume, depth classification, and 1-step Undo/Redo hash check
    let before = canonical_map_hash(sess.map());
    sess.apply(&[Command::CreateWaterVolume {
        spec: water_spec("valley_lake", 32.0, -128.0, true),
    }])
    .unwrap();
    let (after, top_sid) = (canonical_map_hash(sess.map()), water_top_sid(&sess));
    assert!(
        sess.map()
            .entities
            .iter()
            .any(|e| e.classname == "water_lod_control")
            && has_cubemap(&sess, top_sid)
    );
    let d = analyze_water_ford_depths_in_map(sess.map(), 64.0);
    assert!(
        d.shallow_count > 0 && d.caution_count > 0 && d.drown_count > 0,
        "{d:?}"
    );
    assert!(
        d.samples.iter().all(|s| s.depth_hu > 0.0),
        "dry island samples should be skipped"
    );
    sess.undo().unwrap();
    assert_eq!(canonical_map_hash(sess.map()), before);
    sess.redo().unwrap();
    assert_eq!(canonical_map_hash(sess.map()), after);

    // 4. VMF export + re-import roundtrip preserves exact side IDs & passes checks
    let (exp_ov, tmp) = (ov_sids(&sess), TempDir::new("roundtrip"));
    let vmf = tmp.path().join("paket53.vmf");
    sess.export_vmf(&vmf).expect("export vmf");
    let imp = Session::import_vmf(&vmf).expect("import vmf");
    assert_eq!(water_top_sid(&imp), top_sid);
    assert!(has_cubemap(&imp, top_sid));
    let imp_ov = ov_sids(&imp);
    assert!(imp_ov == exp_ov && !imp_ov.is_empty() && imp_ov.is_subset(&disp_sids(&imp)));
    assert_clean(&imp);
}

#[test]
fn paket_53_guardian_autofix_binds_water_cubemaps_in_one_undo_step() {
    let mut sess = Session::new_in_memory();
    let analog = Command::Object {
        name: Some("analog_pool".into()),
        classname: "func_water_analog".into(),
        origin: None,
        properties: BTreeMap::new(),
        blocks: vec![BlockSpec::Box {
            origin: PositionSpec::absolute(1024.0, 0.0, -96.0),
            size: [512.0, 512.0, 128.0],
            material: Some(NODRAW.into()),
        }],
        block_ids: vec![],
        connections: vec![],
    };
    sess.apply(&[
        Command::CreateWaterVolume {
            spec: water_spec("unbound_lake", 32.0, -96.0, false),
        },
        analog,
        Command::Texture {
            target: "analog_pool".into(),
            material: DEFAULT_WATER_MATERIAL.into(),
            face: Some(omni_session::FaceSelector::Cardinal("top".into())),
            u_offset: None,
            v_offset: None,
            u_scale: None,
            v_scale: None,
            rotation: None,
        },
    ])
    .unwrap();
    let unbound_findings: Vec<_> = sess
        .run_checks()
        .findings
        .into_iter()
        .filter(|f| {
            f.code == "water_missing_cubemap_binding"
                && f.fix == Some(SuggestedFix::BindWaterCubemaps)
        })
        .collect();
    assert!(!unbound_findings.is_empty());
    assert!(
        unbound_findings[0].target_ids.len() >= 2,
        "expected both worldspawn and func_water_analog water flagged: {unbound_findings:?}"
    );
    let before = canonical_map_hash(sess.map());
    let s = sess.apply_suggested_fixes(None).unwrap();
    assert!(
        s.applied_codes
            .iter()
            .any(|c| c == "water_missing_cubemap_binding")
            && s.commands_run >= 1
    );
    assert!(!has_code(&sess, "water_missing_cubemap_binding"));
    let analog_top_sid = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "func_water_analog")
        .into_iter()
        .flat_map(|e| e.blocks.iter())
        .flat_map(|b| &b.faces)
        .find(|f| is_water_material(&f.material) && f.plane.normal.z > 0.9)
        .and_then(|f| f.vmf_side_id)
        .expect("func_water_analog top sid");
    assert!(has_cubemap(&sess, analog_top_sid));
    sess.undo().unwrap();
    assert_eq!(canonical_map_hash(sess.map()), before);
    assert!(has_code(&sess, "water_missing_cubemap_binding"));
}

#[test]
fn paket_53_describe_commands_and_live_vbsp_water_road_seal() {
    let all = describe_topic(DescribeKind::Command, "all").expect("describe all");
    for name in CMDS_53 {
        assert!(all.topics.iter().any(|t| t == name), "missing topic {name}");
        let desc = describe_topic(DescribeKind::Command, name).expect(name);
        let parsed: Command =
            serde_json::from_value(desc.example.expect("example")).expect("serde");
        assert!(!desc.summary.is_empty());
        assert!(matches!(
            (name, parsed),
            (&"grade_road_spline", Command::GradeRoadSpline { .. })
                | (&"spray_props", Command::SprayProps { .. })
                | (
                    &"apply_batch_prop_fades",
                    Command::ApplyBatchPropFades { .. }
                )
                | (&"dress_base_area", Command::DressBaseArea { .. })
                | (&"create_water_volume", Command::CreateWaterVolume { .. })
                | (&"bind_water_cubemaps", Command::BindWaterCubemaps)
        ));
    }
    let mut sess = Session::new_in_memory();
    let room = Command::Room {
        name: Some("sky".into()),
        origin: PositionSpec::absolute(-1024.0, -1024.0, -192.0),
        size: [2048.0, 2048.0, 704.0],
        wall_thickness: 32.0,
        wall_material: Some(SKYBOX.into()),
        floor_material: Some(SKYBOX.into()),
        ceiling_material: Some(SKYBOX.into()),
    };
    sess.apply(&[room]).expect("sealed skybox room");
    add_disp_grid(&mut sess, 0.0, 32.0, "DEV/DEV_MEASUREGENERIC01B");
    let fog_kv = [
        ("fogenable", "1"),
        ("spawnflags", "1"),
        ("farz", "49152"),
        ("fogstart", "2048"),
        ("fogend", "16384"),
    ];
    let sun_kv = [("_light", "255 245 220 400"), ("pitch", "-45")];
    sess.apply(&[
        sculpt(SculptBrushKind::Raise, [0.0, 256.0, 0.0], 256.0, 48.0),
        sculpt(SculptBrushKind::Lower, [0.0, -576.0, 0.0], 384.0, 96.0),
        Command::GradeRoadSpline { spec: road_spec() },
        Command::CreateWaterVolume {
            spec: water_spec("sealed_lake", -16.0, -160.0, true),
        },
        pt("spawn1", "info_player_start", [0.0, 768.0, 64.0], &[]),
        pt("sun1", "light_environment", [0.0, 0.0, 384.0], &sun_kv),
        pt("fog1", "env_fog_controller", [0.0, 0.0, 256.0], &fog_kv),
    ])
    .expect("build sealed road+water world");
    let tmp = TempDir::new("vbsp_water_road");
    let vmf = tmp.path().join("paket53_sealed.vmf");
    sess.export_vmf(&vmf).expect("export vmf");
    match check_vmf_seal(&vmf, &VbspCheckOptions::default()) {
        Ok(r) => {
            println!(
                "VBSP water+road seal: success={}, leaked={}, stage={}, rc={}",
                r.success, r.leaked, r.stage, r.return_code
            );
            assert!(r.success && !r.leaked, "VBSP failed: {r:#?}");
        }
        Err(VbspError::GameDirNotFound | VbspError::CompilerNotFound(_)) => {
            println!("VBSP skipped: Empires SDK/compiler not found");
            assert_clean(&Session::import_vmf(&vmf).expect("reimport vmf"));
        }
        Err(err) => panic!("unexpected VBSP error: {err}"),
    }
}
