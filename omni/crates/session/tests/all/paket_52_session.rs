//! Paket 5.2 integration tests for `omni-session`:
//! `Session::insert_landscape`, synthesized `_vN` project persistence & reloading via
//! `load_project_blend_material`, structure stitching / auto-foundations, 1-step atomic undo,
//! `load_custom_heightmap_from_path`, and `stitch_terrain_to_structures` command docs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use std::{env, fs};

use glam::DVec2;
use omni_session::{
    AutosaveConfig, BlockSpec, Command, DescribeKind, LandscapeArchetype, LandscapeConfig,
    PositionSpec, SYNTH_TEX_VERSION, ScatterConfig, Session, canonical_map_hash, default_network,
    is_foundation_block, load_custom_heightmap_from_path, load_project_blend_material,
    parse_commands_json, sample_displacement_height_at, stitch_displacement_seams,
};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("omni_52_sess_{tag}_{}_{id}", std::process::id()));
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

fn fast_autosave() -> AutosaveConfig {
    AutosaveConfig {
        debounce: Duration::from_millis(10),
        max_delay: Duration::from_millis(25),
    }
}

fn snapshot_terrain_tiles(project_dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut tiles = BTreeMap::new();
    let terrain_dir = project_dir.join("terrain");
    for entry in fs::read_dir(&terrain_dir).expect("read terrain dir") {
        let entry = entry.expect("terrain dir entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".disp.json") {
            tiles.insert(name, fs::read(entry.path()).expect("read disp tile"));
        }
    }
    tiles
}

#[test]
fn insert_landscape_synthesizes_stitches_persists_and_undoes_in_one_step() {
    let dir = TempDir::new("mountain_fortress");
    let mut session = Session::new_in_with_config(dir.path(), fast_autosave()).expect("new proj");

    let bunker_min = [0.0, -512.0, 480.0];
    let bunker_size = [384.0, 384.0, 192.0];
    let bunker_max = [
        bunker_min[0] + bunker_size[0],
        bunker_min[1] + bunker_size[1],
        bunker_min[2] + bunker_size[2],
    ];
    let bunker_floor_z = bunker_min[2];

    session
        .apply(&[Command::Block {
            name: Some("bunker_main".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(bunker_min[0], bunker_min[1], bunker_min[2]),
                size: bunker_size,
                material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            },
        }])
        .expect("insert bunker");
    session.save().expect("save pre-landscape state");
    let pre_hash = canonical_map_hash(session.map());
    let pre_undo_len = session.history().undo_len();

    let world_min = DVec2::new(-2048.0, -2048.0);
    let world_max = DVec2::new(2048.0, 2048.0);
    let network = default_network(
        LandscapeArchetype::MountainFortress,
        world_min,
        world_max,
        0.0,
        1024.0,
        77,
    );
    let cfg = LandscapeConfig {
        archetype: LandscapeArchetype::MountainFortress,
        width: 65,
        height: 65,
        world_min,
        world_max,
        base_z: 0.0,
        amplitude_hu: 1024.0,
        seed: 77,
        tiles_x: 4,
        tiles_y: 4,
        cliff_overhangs: true,
        cliff_overhang_depth_hu: 48.0,
        corridors: network.corridors(),
        pockets: network.pockets(),
        auto_foundation_structures: true,
        collar_width_hu: 128.0,
        synthesize_textures: true,
        ..LandscapeConfig::default()
    };

    let summary = session.insert_landscape(&cfg).expect("insert landscape");
    assert_eq!(summary.archetype, LandscapeArchetype::MountainFortress);
    assert!(summary.blocks_added > 0, "expected displacement blocks");
    assert!(
        summary.overhang_vertices > 0,
        "expected foldback-free cliff overhangs on MountainFortress"
    );
    assert!(
        summary.foundations_added >= 1,
        "expected at least one foundation plinth under bunker"
    );
    assert_eq!(summary.pockets.len(), cfg.pockets.len());
    assert!(cfg.pockets.len() >= 6, "two bases and at least 4 resources");
    assert_eq!(
        session.history().undo_len(),
        pre_undo_len + 1,
        "must be 1 undo step"
    );

    // Verify foundation block is present in map.
    assert!(session.map().blocks.iter().any(is_foundation_block));

    // Verify zero terrain vertices inside bunker footprint protrude above bunker floor.
    let mut disp_vertex_hits = 0usize;
    for block in &session.map().blocks {
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in &rec.faces {
            let Some(grid) = block.faces[rf.face_index].displacement.as_ref() else {
                continue;
            };
            if rf.normal_out.z < 0.5 {
                continue;
            }
            let (positions, _) = grid
                .eval_world_positions(&rf.vertices, rf.normal_out)
                .expect("eval disp positions");
            for p in positions {
                if p.x >= bunker_min[0] - 1e-3
                    && p.x <= bunker_max[0] + 1e-3
                    && p.y >= bunker_min[1] - 1e-3
                    && p.y <= bunker_max[1] + 1e-3
                {
                    disp_vertex_hits += 1;
                    assert!(
                        p.z <= bunker_floor_z + 1e-3,
                        "terrain vertex {p:?} protrudes above bunker floor {bunker_floor_z}"
                    );
                }
            }
        }
    }
    assert!(
        disp_vertex_hits > 0,
        "bunker footprint should overlap displacement vertices"
    );

    // Verify inter-tile perimeter seams are already stitched cleanly with zero gaps.
    let mut cloned_blocks = session.map().blocks.clone();
    assert_eq!(
        stitch_displacement_seams(&mut cloned_blocks, &[]),
        0,
        "displacement seams must have zero gaps after insert_landscape"
    );

    // Verify `_vN` synthesized material triad + VMT written under `<project_dir>/materials/omni_synth/`.
    let synth = summary
        .synthesized
        .as_ref()
        .expect("synthesized texture metadata");
    let expected_suffix = format!("_v{SYNTH_TEX_VERSION}");
    assert!(synth.material_name.ends_with(&expected_suffix));
    assert!(synth.material_name.starts_with("omni_synth/"));
    assert_eq!(summary.written_material_files.len(), 4);
    let synth_dir = dir.path().join("materials").join("omni_synth");
    for path in &summary.written_material_files {
        assert!(path.is_file(), "missing written file {}", path.display());
        assert!(
            path.starts_with(&synth_dir),
            "expected {} inside {}",
            path.display(),
            synth_dir.display()
        );
    }

    // Reload synthesized material directly from project directory.
    let blend = load_project_blend_material(dir.path(), &synth.material_name)
        .expect("load project-local synthesized blend material");
    assert_eq!(blend.base.width, 256);
    assert_eq!(blend.base.height, 256);
    assert!(blend.base2.is_some());
    assert!(blend.blend_modulate.is_some());
    assert_eq!(
        load_project_blend_material(dir.path(), "omni_synth/does_not_exist_v1"),
        None
    );

    // Save, verify `terrain/*.disp.json` persists bit-identically across reopen.
    let post_hash = canonical_map_hash(session.map());
    session.save().expect("save landscape project");
    let tiles_before = snapshot_terrain_tiles(dir.path());
    assert!(
        !tiles_before.is_empty(),
        "expected persisted .disp.json tiles"
    );
    drop(session);

    let mut reopened = Session::open(dir.path()).expect("reopen project");
    assert_eq!(canonical_map_hash(reopened.map()), post_hash);
    assert!(load_project_blend_material(dir.path(), &synth.material_name).is_some());
    reopened.save().expect("resave reopened project");
    let tiles_after = snapshot_terrain_tiles(dir.path());
    assert_eq!(
        tiles_before, tiles_after,
        "terrain/*.disp.json tiles must persist bit-identically"
    );
    drop(reopened);

    // Re-open with original undo stack in memory (save doesn't persist history) — test 1-step undo
    // directly on a fresh session run.
    let dir_undo = TempDir::new("mountain_fortress_undo");
    let mut undo_sess =
        Session::new_in_with_config(dir_undo.path(), fast_autosave()).expect("new undo proj");
    undo_sess
        .apply(&[Command::Block {
            name: Some("bunker_main".to_owned()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(bunker_min[0], bunker_min[1], bunker_min[2]),
                size: bunker_size,
                material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            },
        }])
        .expect("insert bunker");
    let expected_pre_hash = canonical_map_hash(undo_sess.map());
    assert_eq!(expected_pre_hash, pre_hash);
    undo_sess
        .insert_landscape(&cfg)
        .expect("insert landscape for undo");
    assert_ne!(canonical_map_hash(undo_sess.map()), expected_pre_hash);
    undo_sess.undo().expect("single-step undo");
    assert_eq!(
        canonical_map_hash(undo_sess.map()),
        expected_pre_hash,
        "1-step undo must restore exact pre-insert canonical map hash"
    );
}

#[test]
fn load_custom_heightmap_pgm_and_insert_landscape() {
    let dir = TempDir::new("custom_pgm");
    let pgm_path = dir.path().join("ramp_16x16.pgm");

    let mut bytes = b"P5\n16 16\n255\n".to_vec();
    for y in 0..16u8 {
        for x in 0..16u8 {
            let val = ((x as u16 * 12) + (y as u16 * 5)).min(255) as u8;
            bytes.push(val);
        }
    }
    fs::write(&pgm_path, &bytes).expect("write PGM P5");

    let grid = load_custom_heightmap_from_path(&pgm_path).expect("load PGM heightmap");
    assert_eq!(grid.width, 16);
    assert_eq!(grid.height, 16);
    assert_eq!(grid.samples_norm.len(), 256);
    // The bottom row of a picture is the south of the map, where terrain rows start.
    assert!((grid.samples_norm[0] - (75.0 / 255.0)).abs() < 1e-5);
    assert!((grid.samples_norm[15] - 1.0).abs() < 1e-6);
    assert!((grid.samples_norm[255] - (180.0 / 255.0)).abs() < 1e-5);

    let missing_err = load_custom_heightmap_from_path(&dir.path().join("missing.pgm"));
    assert!(missing_err.is_err());

    let mut session = Session::new_in_with_config(dir.path(), fast_autosave()).expect("new proj");
    let cfg = LandscapeConfig {
        archetype: LandscapeArchetype::Highlands,
        width: 33,
        height: 33,
        world_min: DVec2::new(-1024.0, -1024.0),
        world_max: DVec2::new(1024.0, 1024.0),
        base_z: 0.0,
        amplitude_hu: 256.0,
        tiles_x: 2,
        tiles_y: 2,
        custom_heightmap: Some(grid),
        ..LandscapeConfig::default()
    };
    let summary = session
        .insert_landscape(&cfg)
        .expect("insert custom heightmap landscape");
    assert!(summary.blocks_added > 0);
    assert!(summary.synthesized.is_none());
    assert!(summary.written_material_files.is_empty());

    // Confirm west-to-east ramp direction survived resampling into displacement vertices.
    let mut z_west = Vec::new();
    let mut z_east = Vec::new();
    for block in &session.map().blocks {
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in &rec.faces {
            let Some(disp) = block.faces[rf.face_index].displacement.as_ref() else {
                continue;
            };
            if rf.normal_out.z < 0.5 {
                continue;
            }
            let (positions, _) = disp
                .eval_world_positions(&rf.vertices, rf.normal_out)
                .expect("eval disp");
            for p in positions {
                if p.x < -900.0 {
                    z_west.push(p.z);
                } else if p.x > 900.0 {
                    z_east.push(p.z);
                }
            }
        }
    }
    let avg_west = z_west.iter().sum::<f64>() / z_west.len().max(1) as f64;
    let avg_east = z_east.iter().sum::<f64>() / z_east.len().max(1) as f64;
    assert!(
        avg_east > avg_west + 120.0,
        "expected east ramp higher than west: west={avg_west}, east={avg_east}"
    );
}

#[test]
fn describe_stitch_terrain_to_structures_returns_docs() {
    let all = Session::describe(DescribeKind::Command, "all").expect("describe all");
    assert!(
        all.topics
            .iter()
            .any(|t| t == "stitch_terrain_to_structures"),
        "expected stitch_terrain_to_structures in command topic list"
    );

    let doc = Session::describe(DescribeKind::Command, "stitch_terrain_to_structures")
        .expect("describe stitch_terrain_to_structures");
    assert_eq!(doc.kind, "command");
    assert_eq!(doc.name, "stitch_terrain_to_structures");
    assert!(!doc.summary.is_empty());
    assert!(doc.fields.len() >= 5);
    let example = doc.example.expect("example JSON");
    let parsed = parse_commands_json(&serde_json::json!([example]))
        .expect("example JSON must parse cleanly");
    assert_eq!(parsed.len(), 1);
}

/// A landscape goes around houses that already stand there instead of burying them.
#[test]
fn landscape_leaves_level_ground_around_existing_buildings() {
    let mut commands = Vec::new();
    // Two houses, one of them away from the middle where a hill would be.
    let houses = [[0.0, 0.0], [1100.0, -900.0]];
    for (i, [x, y]) in houses.into_iter().enumerate() {
        commands.push(Command::Room {
            name: Some(format!("house_{i}")),
            origin: PositionSpec::absolute(x - 256.0, y - 192.0, 0.0),
            size: [512.0, 384.0, 192.0],
            wall_thickness: 16.0,
            wall_material: None,
            floor_material: None,
            ceiling_material: None,
        });
    }

    let (world_min, world_max) = (DVec2::splat(-2048.0), DVec2::splat(2048.0));
    for archetype in [LandscapeArchetype::Highlands, LandscapeArchetype::Canyon] {
        let network = default_network(archetype, world_min, world_max, 0.0, 448.0, 42);
        let cfg = LandscapeConfig {
            archetype,
            terrain_material: archetype.default_material().to_owned(),
            world_min,
            world_max,
            amplitude_hu: 448.0,
            seed: 42,
            corridors: network.corridors(),
            pockets: network.pockets(),
            scatter: Some(ScatterConfig {
                species: Vec::new(),
                max_props: 1200,
                ..ScatterConfig::default()
            }),
            auto_foundation_structures: true,
            ..LandscapeConfig::default()
        };
        let mut session = Session::new_in_memory();
        session.apply(&commands).expect("houses");
        let undo = session.history().undo_len();
        let summary = session.insert_landscape(&cfg).expect("landscape");
        assert_eq!(session.history().undo_len(), undo + 1);
        assert!(summary.props_added > 20, "plants elsewhere");
        for [x, y] in houses {
            for (dx, dy) in [
                (0.0, 0.0),
                (300.0, 0.0),
                (-300.0, 0.0),
                (0.0, 240.0),
                (0.0, -240.0),
            ] {
                let z = sample_displacement_height_at(&session.map().blocks, x + dx, y + dy, None)
                    .expect("ground");
                assert!(
                    z.abs() < 24.0,
                    "{archetype:?}: ground {z:.0} at house {x} {y}"
                );
            }
            let plants = session.map().entities.iter().filter(|e| {
                e.classname == "prop_static"
                    && e.origin()
                        .is_some_and(|o| (o.x - x).abs() < 288.0 && (o.y - y).abs() < 224.0)
            });
            assert_eq!(plants.count(), 0, "{archetype:?}: plants inside a house");
        }
    }
}
