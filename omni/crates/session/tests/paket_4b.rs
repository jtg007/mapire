use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_session::{
    ArchShapeParams, BuildRecipeKind, Command, DescribeKind, PositionSpec, Session,
    canonical_map_hash, parse_commands_json,
};
use serde_json::json;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("omni_session_4b_{label}_{pid}_{id}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn angled_concave_l(dx: f64, dy: f64) -> Vec<[f64; 2]> {
    vec![
        [dx, dy],
        [dx + 192.0, dy + 32.0],
        [dx + 176.0, dy + 96.0],
        [dx + 64.0, dy + 80.0],
        [dx + 48.0, dy + 208.0],
        [dx - 32.0, dy + 176.0],
    ]
}

fn has_material(session: &Session, needle: &str) -> bool {
    session
        .map()
        .blocks
        .iter()
        .chain(session.map().entities.iter().flat_map(|e| &e.blocks))
        .any(|b| {
            b.faces
                .iter()
                .any(|f| f.material.eq_ignore_ascii_case(needle))
        })
}

#[test]
fn describe_covers_all_paket_4b_commands_and_examples_execute() {
    let all = Session::describe(DescribeKind::Command, "all").expect("list commands");
    for cmd in ["arch_shape", "polygon_block", "build_recipe"] {
        assert!(
            all.topics.iter().any(|t| t == cmd),
            "missing `{cmd}` in COMMAND_TOPICS"
        );
        let doc = Session::describe(DescribeKind::Command, cmd).expect("describe command");
        let ex = doc.example.expect("command example");
        let parsed: Command = serde_json::from_value(ex.clone())
            .unwrap_or_else(|e| panic!("example for `{cmd}` failed to parse: {e} ({ex})"));

        let mut session = Session::new_in_memory();
        let summary = session
            .apply(&[parsed])
            .unwrap_or_else(|e| panic!("example for `{cmd}` failed to execute: {e}"));
        assert!(
            !summary.created_ids.is_empty(),
            "example for `{cmd}` should create geometry or entities"
        );
    }

    // Fallback hint lists the new commands on unrecognized command JSON.
    let err = parse_commands_json(&json!([{"cmd": "nonexistent_4b_cmd"}]))
        .expect_err("unknown command should fail");
    let msg = err.to_string();
    for cmd in ["arch_shape", "polygon_block", "build_recipe"] {
        assert!(msg.contains(cmd), "fallback hint missing `{cmd}`: {msg}");
    }
}

#[test]
fn mapire_and_vmf_roundtrip_preserve_paket_4b_hash_undo_tools_and_blast_gate_io() {
    let tmp = TempDir::new("roundtrip_4b");
    let proj_dir = tmp.path().join("paket_4b.mapire");
    let vmf_path = tmp.path().join("paket_4b.vmf");

    let mut session = Session::new_in(&proj_dir).expect("create project");
    // Step 1: baseline polygon slab.
    session
        .apply(&[Command::PolygonBlock {
            name: Some("angled_pad".to_owned()),
            points_xy: angled_concave_l(-800.0, -400.0),
            z_min: 0.0,
            z_max: 48.0,
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            tie_classname: None,
        }])
        .expect("build angled concave polygon block");
    let after_step1_hash = canonical_map_hash(session.map());

    // Step 2: stairs (playerclip), tunnel (VIS collar), and blast gate (collar + relay -> doors).
    session
        .apply(&[
            Command::ArchShape {
                name: Some("access_stairs".to_owned()),
                origin: PositionSpec::absolute(-400.0, 0.0, 0.0),
                shape: ArchShapeParams::Stairs {
                    width_hu: 128.0,
                    length_hu: 256.0,
                    height_hu: 128.0,
                    step_count: 8,
                    auto_player_clip: true,
                },
                yaw_deg: 0.0,
                material: None,
                tie_to_detail: true,
            },
            Command::ArchShape {
                name: Some("entry_tunnel".to_owned()),
                origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                shape: ArchShapeParams::Tunnel {
                    clear_width_hu: 256.0,
                    length_hu: 256.0,
                    wall_height_hu: 128.0,
                    arch_rise_hu: 96.0,
                    thickness_hu: 32.0,
                    segments: 8,
                    liner_material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
                    seal_collar: true,
                },
                yaw_deg: 0.0,
                material: None,
                tie_to_detail: true,
            },
            Command::BuildRecipe {
                name: Some("main_gate".to_owned()),
                recipe: BuildRecipeKind::MountainTunnelBlastGate,
                origin: PositionSpec::absolute(700.0, 0.0, 0.0),
                yaw_deg: 15.0,
                width_hu: Some(320.0),
                length_hu: Some(320.0),
                height_hu: Some(256.0),
                material: None,
            },
        ])
        .expect("build stairs, tunnel, and blast gate");

    let poly_count = session
        .map()
        .blocks
        .iter()
        .filter(|b| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with("angled_pad"))
        })
        .count();
    assert!(
        poly_count >= 2,
        "concave polygon must decompose into >= 2 convex blocks, got {poly_count}"
    );
    assert!(
        has_material(&session, "TOOLS/TOOLSPLAYERCLIP"),
        "expected TOOLS/TOOLSPLAYERCLIP from stairs"
    );
    assert!(
        has_material(&session, "TOOLS/TOOLSNODRAW"),
        "expected TOOLS/TOOLSNODRAW VIS collar from tunnel / blast gate"
    );
    assert!(
        session
            .map()
            .blocks
            .iter()
            .any(|b| b.name.as_deref() == Some("access_stairs_playerclip")),
        "stairs playerclip must remain in worldspawn even when tie_to_detail=true"
    );
    assert!(
        session
            .map()
            .blocks
            .iter()
            .any(|b| b.name.as_deref() == Some("entry_tunnel_seal_top")),
        "tunnel VIS collar must remain in worldspawn even when tie_to_detail=true"
    );

    let io_audit = session.audit_io_logic();
    assert!(
        io_audit.broken_targets.is_empty(),
        "blast gate I/O should have 0 broken targets, got: {:?}",
        io_audit.broken_targets
    );
    assert!(
        io_audit.edge_count >= 2,
        "blast gate logic_relay -> func_door should emit >= 2 I/O edges, got {}",
        io_audit.edge_count
    );

    let final_hash = canonical_map_hash(session.map());
    assert_eq!(session.history().undo_len(), 2);
    session.save().expect("save .mapire");
    session.export_vmf(&vmf_path).expect("export .vmf");
    drop(session);

    // Reopen .mapire -> bit-exact canonical_map_hash and preserved Undo/Redo stack.
    let mut reopened = Session::open(&proj_dir).expect("reopen .mapire");
    assert_eq!(
        canonical_map_hash(reopened.map()),
        final_hash,
        "angled polygon, tunnel, and rotated blast gate must roundtrip 0-ULP bit-exact"
    );
    assert_eq!(reopened.history().undo_len(), 2);
    reopened.undo().expect("undo step 2");
    assert_eq!(canonical_map_hash(reopened.map()), after_step1_hash);
    reopened.redo().expect("redo step 2");
    assert_eq!(canonical_map_hash(reopened.map()), final_hash);

    // Reimport .vmf -> tool materials and blast gate relay I/O stay intact.
    let imported = Session::import_vmf(&vmf_path).expect("reimport .vmf");
    assert!(
        has_material(&imported, "TOOLS/TOOLSPLAYERCLIP"),
        "TOOLS/TOOLSPLAYERCLIP missing after VMF roundtrip"
    );
    assert!(
        has_material(&imported, "TOOLS/TOOLSNODRAW"),
        "TOOLS/TOOLSNODRAW missing after VMF roundtrip"
    );
    let vmf_io = imported.audit_io_logic();
    assert!(
        vmf_io.broken_targets.is_empty(),
        "blast gate I/O broken after VMF roundtrip: {:?}",
        vmf_io.broken_targets
    );
    assert!(
        vmf_io.edge_count >= 2,
        "expected >= 2 I/O edges after VMF roundtrip, got {}",
        vmf_io.edge_count
    );
}

#[cfg(not(windows))]
#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn real_vbsp_seal_passes_all_paket_4b_shapes_and_recipes() {
    use omni_session::BlockSpec;

    let tmp = TempDir::new("vbsp_4b");
    let vmf_path = tmp.path().join("paket_4b_seal.vmf");

    let mut session = Session::new_in_memory();
    session
        .apply(&[
            // Large sealed outer skybox hull via Hollow.
            Command::Block {
                name: Some("outer_hull".to_owned()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(-2048.0, -2048.0, -256.0),
                    size: [4096.0, 4096.0, 1536.0],
                    material: Some("TOOLS/TOOLSSKYBOX".to_owned()),
                },
            },
            Command::Hollow {
                target: "outer_hull".to_owned(),
                wall_thickness: 64.0,
            },
            // 1. Angled concave PolygonBlock.
            Command::PolygonBlock {
                name: Some("poly_angled".to_owned()),
                points_xy: angled_concave_l(-1400.0, -1000.0),
                z_min: 0.0,
                z_max: 64.0,
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
                tie_classname: None,
            },
            // 2. Stairs with auto_player_clip: true.
            Command::ArchShape {
                name: Some("stairs_demo".to_owned()),
                origin: PositionSpec::absolute(-1200.0, -200.0, 0.0),
                shape: ArchShapeParams::Stairs {
                    width_hu: 128.0,
                    length_hu: 256.0,
                    height_hu: 128.0,
                    step_count: 8,
                    auto_player_clip: true,
                },
                yaw_deg: 0.0,
                material: None,
                tie_to_detail: true,
            },
            // 3. Arch & hollow Cylinder.
            Command::ArchShape {
                name: Some("arch_demo".to_owned()),
                origin: PositionSpec::absolute(-1200.0, 500.0, 0.0),
                shape: ArchShapeParams::Arch {
                    width_hu: 256.0,
                    depth_hu: 64.0,
                    wall_height_hu: 128.0,
                    arch_rise_hu: 96.0,
                    thickness_hu: 32.0,
                    segments: 8,
                },
                yaw_deg: 0.0,
                material: None,
                tie_to_detail: false,
            },
            Command::ArchShape {
                name: Some("cyl_demo".to_owned()),
                origin: PositionSpec::absolute(-600.0, 500.0, 0.0),
                shape: ArchShapeParams::Cylinder {
                    radius_hu: 64.0,
                    height_hu: 160.0,
                    sides: 12,
                    hollow_thickness_hu: Some(16.0),
                },
                yaw_deg: 0.0,
                material: None,
                tie_to_detail: false,
            },
            // 4. SymmetricBridge, SymmetricBunker, RetainingWall.
            Command::BuildRecipe {
                name: Some("bridge_demo".to_owned()),
                recipe: BuildRecipeKind::SymmetricBridge,
                origin: PositionSpec::absolute(-200.0, -600.0, 0.0),
                yaw_deg: 0.0,
                width_hu: None,
                length_hu: None,
                height_hu: None,
                material: None,
            },
            Command::BuildRecipe {
                name: Some("bunker_demo".to_owned()),
                recipe: BuildRecipeKind::SymmetricBunker,
                origin: PositionSpec::absolute(400.0, 0.0, 0.0),
                yaw_deg: 0.0,
                width_hu: None,
                length_hu: None,
                height_hu: None,
                material: None,
            },
            Command::BuildRecipe {
                name: Some("wall_demo".to_owned()),
                recipe: BuildRecipeKind::RetainingWall,
                origin: PositionSpec::absolute(400.0, 800.0, 0.0),
                yaw_deg: 0.0,
                width_hu: None,
                length_hu: None,
                height_hu: None,
                material: None,
            },
            // 5. MountainTunnelBlastGate (16-HU NODRAW collar + split func_door + logic_relay).
            Command::BuildRecipe {
                name: Some("gate_demo".to_owned()),
                recipe: BuildRecipeKind::MountainTunnelBlastGate,
                origin: PositionSpec::absolute(1200.0, 0.0, 0.0),
                yaw_deg: 0.0,
                width_hu: None,
                length_hu: None,
                height_hu: None,
                material: None,
            },
        ])
        .expect("build Paket 4.1b VBSP test scene");

    assert!(
        session.audit_io_logic().broken_targets.is_empty(),
        "blast gate I/O must be clean before VBSP check"
    );
    session.export_vmf(&vmf_path).expect("export vmf");
    let vbsp = Session::check_vmf_seal(&vmf_path, None).expect("run real VBSP seal check");
    assert!(
        vbsp.success && !vbsp.leaked,
        "Paket 4.1b geometry failed real VBSP seal check: {vbsp:?}"
    );
}
