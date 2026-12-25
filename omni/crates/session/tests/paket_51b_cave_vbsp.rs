//! Paket 5.1b real native VBSP seal integration test for a sculpted 3D cave chamber.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs};

use omni_session::{Command, PositionSpec, SculptBrushKind, SculptStrokeSpec, Session};
use omni_source::{VbspCheckOptions, VbspError, check_vmf_seal};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_51b_cave_{tag}_{}_{id}", std::process::id()));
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

fn block_id_by_name(sess: &Session, name: &str) -> String {
    sess.map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some(name))
        .expect(name)
        .id
        .clone()
}

fn sculpt_cmd(
    brush: SculptBrushKind,
    samples: Vec<[f64; 3]>,
    radius_hu: f64,
    strength_hu: f64,
    target_ids: Vec<String>,
    brush_normal: Option<[f64; 3]>,
    target_alpha: Option<f32>,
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
            biome_slope_deg: None,
        },
        auto_stitch: true,
        reground_entities: true,
    }
}

fn point_ent(
    name: &str,
    classname: &str,
    pos: [f64; 3],
    properties: BTreeMap<String, String>,
) -> Command {
    Command::Object {
        name: Some(name.to_owned()),
        classname: classname.to_owned(),
        origin: Some(PositionSpec::absolute(pos[0], pos[1], pos[2])),
        properties,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

fn block_max_disp_y(sess: &Session, block_id: &str) -> f64 {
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
    pos.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn sculpted_3d_cave_passes_real_vbsp_seal_check() {
    let mut sess = Session::new_in_memory();
    let mat = sess.assets().list_blend_materials("", 1).into_iter().next();

    sess.apply(&[Command::CreateCaveShell {
        name: Some("grotto".to_owned()),
        origin: PositionSpec::absolute(0.0, 0.0, 160.0),
        size: [512.0, 512.0, 320.0],
        wall_thickness: 32.0,
        material: mat,
        open_south: false,
    }])
    .expect("create enclosed cave shell");

    let north_id = block_id_by_name(&sess, "grotto.north");
    let east_id = block_id_by_name(&sess, "grotto.east");

    // Deeply carve north (+Y ~120 HU past original wall) and east overhang pockets, blend alpha,
    // and re-run SealDisplacementBacksides to replace outer nodraw seals around the carved cavern.
    sess.apply(&[
        sculpt_cmd(
            SculptBrushKind::CaveCarve,
            vec![[0.0, 256.0, 160.0]],
            224.0,
            60.0,
            vec![north_id.clone()],
            Some([0.0, -1.0, 0.0]),
            None,
        ),
        sculpt_cmd(
            SculptBrushKind::CaveCarve,
            vec![[0.0, 316.0, 160.0]],
            224.0,
            60.0,
            vec![north_id.clone()],
            Some([0.0, -1.0, 0.15]),
            None,
        ),
        sculpt_cmd(
            SculptBrushKind::CaveCarve,
            vec![[256.0, 0.0, 192.0]],
            128.0,
            24.0,
            vec![east_id],
            Some([-1.0, 0.0, 0.2]),
            None,
        ),
        sculpt_cmd(
            SculptBrushKind::PaintAlpha,
            vec![[0.0, 256.0, 160.0]],
            160.0,
            96.0,
            vec![north_id.clone()],
            None,
            Some(210.0),
        ),
        Command::SealDisplacementBacksides {
            targets: Vec::new(),
            thickness_hu: 32.0,
            margin_hu: 16.0,
        },
        point_ent(
            "cave_spawn",
            "info_player_start",
            [0.0, 0.0, 96.0],
            BTreeMap::new(),
        ),
        point_ent(
            "cave_light",
            "light",
            [0.0, 0.0, 224.0],
            BTreeMap::from([("_light".to_owned(), "255 232 192 240".to_owned())]),
        ),
    ])
    .expect("sculpt cave, reseal backsides, and place interior entities");

    let max_y = block_max_disp_y(&sess, &north_id);
    println!("Deep carved north wall max_y={max_y:.2} HU (original plane y=256.0 HU)");
    assert!(
        max_y >= 340.0,
        "expected deep outward carve past original seal plane (y=288), got max_y={max_y:.2}"
    );

    let report = sess.run_checks();
    assert_eq!(report.error_count(), 0, "{:#?}", report.findings);
    for code in [
        "unsealed_cave_displacement",
        "disp_power4_risk",
        "disp_qhull_geometry_risk",
    ] {
        assert!(
            !report.findings.iter().any(|f| f.code == code),
            "{code}: {:#?}",
            report.findings
        );
    }

    let tmp = TempDir::new("vbsp_cave");
    let vmf_path = tmp.path().join("sculpted_cave.vmf");
    sess.export_vmf(&vmf_path).expect("export cave vmf");

    match check_vmf_seal(&vmf_path, &VbspCheckOptions::default()) {
        Ok(res) => {
            println!(
                "VBSP cave seal check: success={}, leaked={}, stage={}, rc={}",
                res.success, res.leaked, res.stage, res.return_code
            );
            assert!(
                res.success && !res.leaked,
                "VBSP cave seal failed: {res:#?}"
            );
        }
        Err(VbspError::GameDirNotFound | VbspError::CompilerNotFound(_)) => {
            println!("VBSP skipped: Empires SDK/compiler not found");
            let imp = Session::import_vmf(&vmf_path).expect("reimport cave vmf");
            assert!(
                !imp.run_checks()
                    .findings
                    .iter()
                    .any(|f| f.code == "unsealed_cave_displacement")
            );
        }
        Err(err) => panic!("unexpected VBSP error: {err}"),
    }
}
