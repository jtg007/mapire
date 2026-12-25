//! Paket 5.1b integration tests for `omni-session`:
//! `SessionBlendMaterial` / `AssetStreamer` async decoding, `PaintAlpha` / `MultiBiome`
//! persistence & undo, 1-click guardian auto-fixes for Power-4 and unsealed cave displacements,
//! command docs, and real native VBSP seal verification of a sculpted 3D cave chamber.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use std::{env, fs};

use omni_map::{Block, Map, create_displacement_on_block};
use omni_session::{
    AssetStreamEvent, AssetStreamer, AutosaveConfig, BlockSpec, Command, DescribeKind,
    MaterialCategory, PositionSpec, SculptBrushKind, SculptStrokeSpec, Session,
    SessionBlendMaterial, canonical_map_hash, is_cave_seal_block, parse_commands_json,
    stitch_displacement_alphas,
};
use omni_source::export_vmf;
use serde_json::json;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_51b_sess_{tag}_{}_{id}", std::process::id()));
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

#[allow(clippy::too_many_arguments)]
fn sculpt_cmd(
    brush: SculptBrushKind,
    samples: Vec<[f64; 3]>,
    radius_hu: f64,
    strength_hu: f64,
    target_ids: Vec<String>,
    brush_normal: Option<[f64; 3]>,
    target_alpha: Option<f32>,
    biome_slope_deg: Option<f64>,
) -> Command {
    Command::SculptDisplacement {
        stroke: SculptStrokeSpec {
            brush,
            samples,
            radius_hu,
            strength_hu,
            falloff: 0.5,
            target_z: None,
            target_ids,
            brush_normal,
            target_alpha,
            biome_slope_deg,
        },
        auto_stitch: true,
        reground_entities: true,
    }
}

fn drain_all_until(streamer: &mut AssetStreamer, timeout: Duration) -> Vec<AssetStreamEvent> {
    let deadline = Instant::now() + timeout;
    let mut events = Vec::new();
    while streamer.pending_count() > 0 && Instant::now() < deadline {
        let batch = streamer.drain_ready(8);
        if batch.is_empty() {
            std::thread::sleep(Duration::from_millis(5));
        } else {
            events.extend(batch);
        }
    }
    events
}

fn create_2x1_disp_session(dir: &Path) -> (Session, Vec<String>) {
    let cfg = AutosaveConfig {
        debounce: Duration::from_millis(10),
        max_delay: Duration::from_millis(25),
    };
    let mut sess = Session::new_in_with_config(dir, cfg).expect("create project");
    let cmds: Vec<Command> = (0..2)
        .map(|c| Command::Block {
            name: Some(format!("tile_{c}")),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(c as f64 * 256.0, 0.0, -64.0),
                size: [256.0, 256.0, 64.0],
                material: Some("NATURE/BLENDGRASSDIRT001A".to_owned()),
            },
        })
        .collect();
    let ids = sess.apply(&cmds).expect("create 2x1 tiles").created_ids;
    sess.apply(&[Command::CreateDisplacement {
        targets: ids.clone(),
        face_indices: Vec::new(),
        power: 3,
    }])
    .expect("create displacements");
    sess.save().expect("save baseline");
    (sess, ids)
}

fn top_disp_alphas(sess: &Session, block_id: &str) -> Vec<f32> {
    sess.map()
        .blocks
        .iter()
        .find(|b| b.id == block_id)
        .expect("block exists")
        .faces
        .iter()
        .find_map(|f| f.displacement.as_ref())
        .expect("displacement exists")
        .alphas
        .clone()
}

fn disp_alpha_at(sess: &Session, block_id: &str, target: [f64; 3]) -> f32 {
    let blk = sess
        .map()
        .blocks
        .iter()
        .find(|b| b.id == block_id)
        .expect("block exists");
    let rec = blk.reconstruct().expect("reconstruct block");
    let rf = rec
        .faces
        .iter()
        .find(|f| blk.faces[f.face_index].displacement.is_some())
        .expect("disp face");
    let grid = blk.faces[rf.face_index]
        .displacement
        .as_ref()
        .expect("grid");
    let (pos, _) = grid
        .eval_world_positions(&rf.vertices, rf.normal_out.normalize_or_zero())
        .expect("eval positions");
    let t = glam::DVec3::from_array(target);
    let (idx, _) = pos
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.distance_squared(t).total_cmp(&b.distance_squared(t)))
        .expect("nearest vertex");
    grid.alphas[idx]
}

fn list_disp_files(terrain_dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(terrain_dir)
        .expect("read terrain dir")
        .filter_map(Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.ends_with(".disp.json"))
        .collect();
    names.sort();
    names
}

fn write_power4_vmf(out_path: &Path) {
    let mut map = Map::sealed_test_room().expect("sealed room");
    let mut blk = Block::from_aabb(
        "p4_tile",
        glam::DVec3::new(-64.0, -64.0, 16.0),
        glam::DVec3::new(64.0, 64.0, 48.0),
        "NATURE/DIRTFLOOR001A",
    )
    .expect("p4 block");
    let top_fi = blk
        .faces
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.plane.normal.z.total_cmp(&b.plane.normal.z))
        .expect("top face")
        .0;
    create_displacement_on_block(&mut blk, &[top_fi], 4).expect("power 4 disp");
    map.blocks.push(blk);
    let vmf = export_vmf(&map).expect("export power 4 vmf");
    fs::write(out_path, vmf).expect("write power 4 vmf");
}

#[test]
fn blend_materials_listing_and_asset_streamer_decode() {
    // Verify public re-exports remain wired.
    let _ = stitch_displacement_alphas;
    let sess = Session::new_in_memory();
    let catalog = sess.assets();

    let all_blends = catalog.list_blend_materials("", 25);
    assert!(!all_blends.is_empty(), "blend catalog must never be empty");
    let mut seen_non_nature = false;
    for mat in &all_blends {
        let low = mat.replace('\\', "/").to_ascii_lowercase();
        assert!(low.contains("blend"), "unexpected non-blend `{mat}`");
        assert!(
            !low.starts_with("dev/") && !low.starts_with("tools/") && !low.starts_with("models/"),
            "excluded prefix leaked: `{mat}`"
        );
        let is_nature_first =
            low.starts_with("common/nature/blend") || low.starts_with("nature/blend");
        if !is_nature_first {
            seen_non_nature = true;
        } else {
            assert!(
                !seen_non_nature,
                "nature blend sorted after non-nature: {mat}"
            );
        }
    }
    assert_eq!(catalog.list_blend_materials("", 0).len(), 1);
    assert_eq!(catalog.list_blend_materials("", 1).len(), 1);
    assert!(
        catalog
            .list_blend_materials("___no_such_blend_xyz___", 10)
            .is_empty()
    );

    let mut streamer = AssetStreamer::new();
    let missing_key = "nonexistent/omni_51b_missing_blend";
    assert!(streamer.request_texture(missing_key));
    let mut expected_blend: Option<String> = None;
    let mut expected_single: Option<String> = None;

    if catalog.has_live_materials() {
        for cand in catalog.list_blend_materials("", 60) {
            if let Some(loaded) = catalog.load_blend_material(&cand)
                && (loaded.base2.is_some() || loaded.blend_modulate.is_some())
            {
                assert!(loaded.base.width > 0 && loaded.base.height > 0);
                assert_eq!(
                    loaded.base.rgba8.len(),
                    (loaded.base.width * loaded.base.height * 4) as usize
                );
                let norm = cand.replace('\\', "/").to_ascii_lowercase();
                assert!(streamer.request_texture(&cand));
                assert!(!streamer.request_texture(&cand));
                expected_blend = Some(norm);
                break;
            }
        }
        for cand in catalog.search_brush_materials("concrete", MaterialCategory::Concrete, 10) {
            if let Some(loaded) = catalog.load_blend_material(&cand)
                && loaded.base2.is_none()
                && loaded.blend_modulate.is_none()
            {
                let norm = cand.replace('\\', "/").to_ascii_lowercase();
                assert!(streamer.request_texture(&cand));
                expected_single = Some(norm);
                break;
            }
        }
    } else {
        assert!(catalog.load_blend_material(&all_blends[0]).is_none());
    }

    let events = drain_all_until(&mut streamer, Duration::from_secs(20));
    assert_eq!(streamer.pending_count(), 0);
    assert!(events.iter().any(|ev| matches!(
        ev,
        AssetStreamEvent::TextureMissing { key } if key == missing_key
    )));

    if let Some(exp) = expected_blend {
        let matched = events.into_iter().find_map(|ev| match ev {
            AssetStreamEvent::BlendMaterialReady { key, material } if key == exp => Some(material),
            _ => None,
        });
        let blend: SessionBlendMaterial = matched.expect("expected BlendMaterialReady");
        assert!(blend.base2.is_some() || blend.blend_modulate.is_some());
    } else if let Some(exp) = expected_single {
        assert!(events.iter().any(|ev| matches!(
            ev,
            AssetStreamEvent::TextureReady { key, .. } if key == &exp
        )));
    }
}

#[test]
fn paint_alpha_and_multi_biome_cow_save_reload_and_undo() {
    let tmp = TempDir::new("paint");
    let proj_dir = tmp.path().join("paint.mapire");
    let (mut sess, ids) = create_2x1_disp_session(&proj_dir);
    let base_hash = canonical_map_hash(sess.map());

    sess.apply(&[sculpt_cmd(
        SculptBrushKind::PaintAlpha,
        vec![[240.0, 128.0, 0.0]],
        96.0,
        64.0,
        vec![ids[0].clone()],
        None,
        Some(200.0),
        None,
    )])
    .expect("paint alpha");

    let painted_hash = canonical_map_hash(sess.map());
    assert_ne!(painted_hash, base_hash);
    let a0 = disp_alpha_at(&sess, &ids[0], [256.0, 128.0, 0.0]);
    let a1 = disp_alpha_at(&sess, &ids[1], [256.0, 128.0, 0.0]);
    assert!(
        a0 > 1.0 && (a0 - a1).abs() < 1e-3,
        "seam alpha {a0} vs {a1}"
    );
    sess.undo().expect("undo paint");
    assert_eq!(canonical_map_hash(sess.map()), base_hash);
    sess.redo().expect("redo paint");
    assert_eq!(canonical_map_hash(sess.map()), painted_hash);

    sess.apply(&[sculpt_cmd(
        SculptBrushKind::Ramp,
        vec![[32.0, 128.0, 0.0], [224.0, 128.0, 160.0]],
        140.0,
        64.0,
        vec![ids[0].clone()],
        None,
        None,
        None,
    )])
    .expect("sculpt ramp");
    let pre_biome_hash = canonical_map_hash(sess.map());

    sess.apply(&[sculpt_cmd(
        SculptBrushKind::MultiBiome,
        vec![[160.0, 128.0, 80.0]],
        200.0,
        64.0,
        Vec::new(),
        None,
        None,
        Some(25.0),
    )])
    .expect("multi biome");
    let biome_hash = canonical_map_hash(sess.map());
    let biome_alphas = top_disp_alphas(&sess, &ids[0]);
    assert!(
        biome_alphas.iter().copied().fold(0.0_f32, f32::max) > 100.0,
        "expected MultiBiome alpha > 100"
    );

    sess.save().expect("save biome terrain");
    assert_eq!(list_disp_files(&proj_dir.join("terrain")).len(), 2);

    sess.undo().expect("undo multi biome");
    assert_eq!(canonical_map_hash(sess.map()), pre_biome_hash);
    sess.redo().expect("redo multi biome");
    assert_eq!(canonical_map_hash(sess.map()), biome_hash);
    drop(sess);

    let reopened = Session::open(&proj_dir).expect("reopen paint project");
    assert_eq!(canonical_map_hash(reopened.map()), biome_hash);
    assert_eq!(top_disp_alphas(&reopened, &ids[0]), biome_alphas);
}

#[test]
fn guardian_autofix_downgrades_power4_and_seals_cave_displacements() {
    let tmp = TempDir::new("guardian");
    let p4_vmf = tmp.path().join("power4.vmf");
    write_power4_vmf(&p4_vmf);

    let mut p4_sess = Session::import_vmf(&p4_vmf).expect("import power4 vmf");
    let before_p4 = p4_sess.run_checks();
    assert!(
        before_p4
            .findings
            .iter()
            .any(|f| f.code == "disp_power4_risk"),
        "expected disp_power4_risk in {:#?}",
        before_p4.findings
    );
    let undo_before = p4_sess.history().undo_len();
    let p4_hash_before = canonical_map_hash(p4_sess.map());
    let fix_p4 = p4_sess
        .apply_suggested_fixes(Some(&["disp_power4_risk".to_owned()]))
        .expect("autofix power4");
    assert!(
        fix_p4
            .applied_codes
            .contains(&"disp_power4_risk".to_owned())
    );
    assert_eq!(p4_sess.history().undo_len(), undo_before + 1);
    assert!(
        !p4_sess
            .run_checks()
            .findings
            .iter()
            .any(|f| f.code == "disp_power4_risk")
    );
    assert!(
        p4_sess
            .map()
            .blocks
            .iter()
            .flat_map(|b| b.faces.iter())
            .filter_map(|f| f.displacement.as_ref())
            .all(|g| g.power <= 3)
    );
    p4_sess.undo().expect("undo downgrade");
    assert_eq!(canonical_map_hash(p4_sess.map()), p4_hash_before);

    // Unsealed vertical cave wall displacement -> auto-fix adds watertight NODRAW seals.
    let mut cave_sess = Session::new_in_memory();
    let wall_id = cave_sess
        .apply(&[Command::Block {
            name: Some("cave_wall".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                size: [32.0, 256.0, 256.0],
                material: Some("NATURE/ROCKWALL001A".to_owned()),
            },
        }])
        .expect("wall")
        .created_ids
        .remove(0);
    cave_sess
        .apply(&[Command::CreateDisplacement {
            targets: vec![wall_id],
            face_indices: vec![2],
            power: 3,
        }])
        .expect("vertical disp");
    let before_seal = cave_sess.run_checks();
    assert!(
        before_seal
            .findings
            .iter()
            .any(|f| f.code == "unsealed_cave_displacement"),
        "expected unsealed_cave_displacement in {:#?}",
        before_seal.findings
    );
    let undo_seal_before = cave_sess.history().undo_len();
    let fix_seal = cave_sess
        .apply_suggested_fixes(Some(&["unsealed_cave_displacement".to_owned()]))
        .expect("autofix cave seal");
    assert!(
        fix_seal
            .applied_codes
            .contains(&"unsealed_cave_displacement".to_owned())
    );
    assert_eq!(cave_sess.history().undo_len(), undo_seal_before + 1);
    assert!(cave_sess.map().blocks.iter().any(is_cave_seal_block));
    assert!(
        !cave_sess
            .run_checks()
            .findings
            .iter()
            .any(|f| f.code == "unsealed_cave_displacement")
    );
}

#[test]
fn describe_documents_paket_51b_cave_and_sculpt_commands() {
    let all = Session::describe(DescribeKind::Command, "all").expect("describe all");
    for name in [
        "sculpt_displacement",
        "create_cave_shell",
        "seal_displacement_backsides",
        "downgrade_displacement_power",
    ] {
        assert!(all.topics.iter().any(|t| t == name), "missing `{name}`");
        let doc = Session::describe(DescribeKind::Command, name).expect("describe command");
        assert!(!doc.summary.is_empty());
        let ex = doc.example.expect("example");
        assert_eq!(
            parse_commands_json(&json!([ex]))
                .expect("valid example")
                .len(),
            1
        );
    }
    let sculpt = Session::describe(DescribeKind::Command, "sculpt_displacement")
        .expect("describe sculpt_displacement");
    for brush in [
        "raise",
        "lower",
        "smooth",
        "flatten",
        "cliff",
        "ramp",
        "paint_alpha",
        "multi_biome",
        "cave_carve",
    ] {
        assert!(
            sculpt.summary.to_ascii_lowercase().contains(brush),
            "missing brush `{brush}` in `{}`",
            sculpt.summary
        );
    }
    assert!(sculpt.fields[0].note.contains("brush_normal"));
    assert!(sculpt.fields[0].note.contains("target_alpha"));
    assert!(sculpt.fields[0].note.contains("biome_slope_deg"));
}
