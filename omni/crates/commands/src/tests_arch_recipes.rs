use glam::DVec3;
use omni_map::{Block, Map, validate_csg_solid};

use crate::{ArchShapeParams, BuildRecipeKind, Command, History, PositionSpec, canonical_map_hash};

const NODRAW: &str = "TOOLS/TOOLSNODRAW";
const PLAYERCLIP: &str = "TOOLS/TOOLSPLAYERCLIP";
const METAL_WALL: &str = "METAL/METALWALL001A";

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-4
}

fn is_pure(blk: &Block, mat: &str) -> bool {
    !blk.faces.is_empty() && blk.faces.iter().all(|f| f.material == mat)
}

fn assert_all_valid(map: &Map) {
    for blk in &map.blocks {
        validate_csg_solid(blk).unwrap_or_else(|e| panic!("world block {}: {e}", blk.id));
    }
    for ent in &map.entities {
        for blk in &ent.blocks {
            validate_csg_solid(blk)
                .unwrap_or_else(|e| panic!("entity block {} in {}: {e}", blk.id, ent.id));
        }
    }
}

fn qbounds(blocks: &[&Block]) -> Vec<([i64; 3], [i64; 3])> {
    let q = |v: DVec3| {
        [
            (v.x * 100.0).round() as i64,
            (v.y * 100.0).round() as i64,
            (v.z * 100.0).round() as i64,
        ]
    };
    let mut out: Vec<_> = blocks
        .iter()
        .map(|b| {
            let bb = b.bounds().unwrap();
            (q(bb.min), q(bb.max))
        })
        .collect();
    out.sort();
    out
}

fn assert_sym(blocks: &[&Block], mirror_y: bool) {
    let orig = qbounds(blocks);
    let mut mirrored: Vec<_> = orig
        .iter()
        .map(|(lo, hi)| {
            if mirror_y {
                ([lo[0], -hi[1], lo[2]], [hi[0], -lo[1], hi[2]])
            } else {
                ([-hi[0], lo[1], lo[2]], [-lo[0], hi[1], hi[2]])
            }
        })
        .collect();
    mirrored.sort();
    assert_eq!(orig, mirrored, "mirror_y={mirror_y} symmetry failed");
}

fn arch_cmd(
    name: Option<&str>,
    x: f64,
    shape: ArchShapeParams,
    yaw_deg: f64,
    material: Option<&str>,
    tie_to_detail: bool,
) -> Command {
    Command::ArchShape {
        name: name.map(str::to_string),
        origin: PositionSpec::absolute(x, 0.0, 0.0),
        shape,
        yaw_deg,
        material: material.map(str::to_string),
        tie_to_detail,
    }
}

fn recipe_cmd(
    name: Option<&str>,
    recipe: BuildRecipeKind,
    origin: [f64; 3],
    yaw_deg: f64,
    dims: [Option<f64>; 3],
) -> Command {
    Command::BuildRecipe {
        name: name.map(str::to_string),
        recipe,
        origin: PositionSpec::Absolute(origin),
        yaw_deg,
        width_hu: dims[0],
        length_hu: dims[1],
        height_hu: dims[2],
        material: None,
    }
}

fn blocks_with_prefix<'a>(map: &'a Map, prefix: &str) -> Vec<&'a Block> {
    map.blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
        .filter(|b| b.name.as_deref().is_some_and(|n| n.starts_with(prefix)))
        .collect()
}

fn ent_named<'a>(map: &'a Map, name: &str) -> &'a omni_map::Entity {
    map.entities
        .iter()
        .find(|e| e.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing entity {name}"))
}

#[test]
fn serde_round_trip_and_defaults_for_new_commands() {
    let cases = [
        r#"{"cmd":"arch_shape","origin":[0,0,0],"shape":"arch","width_hu":256,"depth_hu":64,"wall_height_hu":96,"arch_rise_hu":64,"thickness_hu":16}"#,
        r#"{"cmd":"arch_shape","origin":[0,0,0],"shape":"tunnel","clear_width_hu":320,"length_hu":256,"wall_height_hu":160,"arch_rise_hu":96,"thickness_hu":32}"#,
        r#"{"cmd":"arch_shape","origin":[0,0,0],"shape":"stairs","width_hu":128,"length_hu":192,"height_hu":96}"#,
        r#"{"cmd":"arch_shape","origin":[0,0,0],"shape":"cylinder","radius_hu":64,"height_hu":128}"#,
        r#"{"cmd":"arch_shape","origin":[0,0,0],"shape":"wedge","size":[64,128,64]}"#,
        r#"{"cmd":"polygon_block","points_xy":[[0,0],[64,0],[64,64],[0,64]],"z_min":0,"z_max":32}"#,
        r#"{"cmd":"build_recipe","recipe":"symmetric_bridge","origin":[0,0,0]}"#,
        r#"{"cmd":"build_recipe","recipe":"symmetric_bunker","origin":[0,0,0]}"#,
        r#"{"cmd":"build_recipe","recipe":"retaining_wall","origin":[0,0,0]}"#,
        r#"{"cmd":"build_recipe","recipe":"mountain_tunnel_blast_gate","origin":[0,0,0]}"#,
    ];
    let parsed: Vec<Command> = cases
        .iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert!(matches!(
        &parsed[0],
        Command::ArchShape {
            yaw_deg,
            tie_to_detail: false,
            shape: ArchShapeParams::Arch { segments: 8, .. },
            ..
        } if *yaw_deg == 0.0
    ));
    assert!(matches!(
        &parsed[1],
        Command::ArchShape {
            shape: ArchShapeParams::Tunnel {
                segments: 8,
                seal_collar: true,
                ..
            },
            ..
        }
    ));
    assert!(matches!(
        &parsed[2],
        Command::ArchShape {
            shape: ArchShapeParams::Stairs {
                step_count: 8,
                auto_player_clip: true,
                ..
            },
            ..
        }
    ));
    for cmd in parsed {
        let back: Command = serde_json::from_str(&serde_json::to_string(&cmd).unwrap()).unwrap();
        assert_eq!(cmd, back);
    }
}

#[test]
fn all_five_arch_shapes_respect_detail_and_worldspawn_invariants() {
    let cmds = vec![
        arch_cmd(
            Some("arch1"),
            0.0,
            ArchShapeParams::Arch {
                width_hu: 256.0,
                depth_hu: 48.0,
                wall_height_hu: 96.0,
                arch_rise_hu: 64.0,
                thickness_hu: 24.0,
                segments: 6,
            },
            0.0,
            None,
            false,
        ),
        arch_cmd(
            Some("cyl_solid"),
            512.0,
            ArchShapeParams::Cylinder {
                radius_hu: 64.0,
                height_hu: 128.0,
                sides: 8,
                hollow_thickness_hu: None,
            },
            22.5,
            None,
            true,
        ),
        arch_cmd(
            Some("cyl_hollow"),
            768.0,
            ArchShapeParams::Cylinder {
                radius_hu: 96.0,
                height_hu: 128.0,
                sides: 8,
                hollow_thickness_hu: Some(16.0),
            },
            0.0,
            None,
            false,
        ),
        arch_cmd(
            Some("wedge1"),
            1024.0,
            ArchShapeParams::Wedge {
                size: [64.0, 128.0, 64.0],
            },
            90.0,
            None,
            false,
        ),
        arch_cmd(
            Some("stair1"),
            1536.0,
            ArchShapeParams::Stairs {
                width_hu: 128.0,
                length_hu: 192.0,
                height_hu: 96.0,
                step_count: 6,
                auto_player_clip: true,
            },
            0.0,
            None,
            true,
        ),
        arch_cmd(
            Some("tun1"),
            2048.0,
            ArchShapeParams::Tunnel {
                clear_width_hu: 320.0,
                length_hu: 256.0,
                wall_height_hu: 160.0,
                arch_rise_hu: 96.0,
                thickness_hu: 32.0,
                segments: 6,
                liner_material: Some("CONCRETE/CONCRETEFLOOR001A".into()),
                seal_collar: true,
            },
            0.0,
            Some("CONCRETE/CONCRETEWALL001A"),
            true,
        ),
    ];

    let (h, out) = History::new(Map::new()).apply(&cmds).unwrap();
    assert_all_valid(h.map());
    assert!(!out.created_ids.is_empty());

    let stair_ent = ent_named(h.map(), "stair1");
    assert_eq!(
        (stair_ent.classname.as_str(), stair_ent.blocks.len()),
        ("func_detail", 6)
    );
    let clip = h
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("stair1_playerclip"))
        .unwrap();
    assert!(is_pure(clip, PLAYERCLIP));

    let tun_ent = ent_named(h.map(), "tun1");
    assert_eq!(
        (tun_ent.classname.as_str(), tun_ent.blocks.len()),
        ("func_detail", 9)
    );
    let collar = blocks_with_prefix(h.map(), "tun1_seal_");
    assert_eq!(collar.len(), 4);
    assert!(collar.iter().all(|b| is_pure(b, NODRAW)));

    let before = canonical_map_hash(h.map());
    let bad = arch_cmd(
        None,
        0.0,
        ArchShapeParams::Cylinder {
            radius_hu: 32.0,
            height_hu: 64.0,
            sides: 8,
            hollow_thickness_hu: Some(32.0),
        },
        0.0,
        None,
        false,
    );
    assert!(h.apply(&[bad]).is_err());
    assert_eq!(canonical_map_hash(h.map()), before);
}

#[test]
fn polygon_block_handles_convex_concave_diagonal_entity_and_rollback() {
    let (h, _) = History::new(Map::new())
        .apply(&[
            Command::PolygonBlock {
                name: Some("sq".into()),
                points_xy: vec![[0.0, 0.0], [128.0, 0.0], [128.0, 64.0], [0.0, 64.0]],
                z_min: 0.0,
                z_max: 48.0,
                material: None,
                tie_classname: None,
            },
            Command::PolygonBlock {
                name: Some("lshape".into()),
                points_xy: vec![
                    [256.0, 0.0],
                    [384.0, 0.0],
                    [384.0, 64.0],
                    [320.0, 64.0],
                    [320.0, 128.0],
                    [256.0, 128.0],
                ],
                z_min: 0.0,
                z_max: 64.0,
                material: Some("CONCRETE/CONCRETEWALL001A".into()),
                tie_classname: None,
            },
            Command::PolygonBlock {
                name: Some("diag_wing".into()),
                points_xy: vec![[512.0, 0.0], [544.0, 0.0], [608.0, 96.0], [576.0, 96.0]],
                z_min: 0.0,
                z_max: 96.0,
                material: None,
                tie_classname: Some("func_brush".into()),
            },
        ])
        .unwrap();
    assert_all_valid(h.map());
    assert!(
        h.map()
            .blocks
            .iter()
            .any(|b| b.name.as_deref() == Some("sq"))
    );
    assert_eq!(blocks_with_prefix(h.map(), "lshape_part_").len(), 2);
    let wing = ent_named(h.map(), "diag_wing");
    assert_eq!(
        (wing.classname.as_str(), wing.blocks.len()),
        ("func_brush", 1)
    );

    let before = canonical_map_hash(h.map());
    let bowtie = Command::PolygonBlock {
        name: Some("bad".into()),
        points_xy: vec![[0.0, 0.0], [64.0, 64.0], [64.0, 0.0], [0.0, 64.0]],
        z_min: 0.0,
        z_max: 32.0,
        material: None,
        tie_classname: None,
    };
    assert!(h.apply(&[bowtie]).is_err());
    assert_eq!(canonical_map_hash(h.map()), before);
}

#[test]
fn bridge_bunker_and_retaining_wall_are_symmetric_and_tank_safe() {
    let (h, _) = History::new(Map::new())
        .apply(&[
            recipe_cmd(
                Some("br"),
                BuildRecipeKind::SymmetricBridge,
                [0.0, 0.0, 0.0],
                0.0,
                [Some(128.0), Some(512.0), Some(96.0)],
            ),
            recipe_cmd(
                Some("bk"),
                BuildRecipeKind::SymmetricBunker,
                [0.0, 0.0, 0.0],
                0.0,
                [None, None, None],
            ),
            recipe_cmd(
                Some("rw"),
                BuildRecipeKind::RetainingWall,
                [0.0, 0.0, 0.0],
                0.0,
                [None, None, None],
            ),
        ])
        .unwrap();
    assert_all_valid(h.map());

    let br = blocks_with_prefix(h.map(), "br_");
    assert_sym(&br, false);
    assert_sym(&br, true);
    assert_eq!(br.iter().filter(|b| is_pure(b, PLAYERCLIP)).count(), 2);
    let lp = br
        .iter()
        .find(|b| b.name.as_deref() == Some("br_parapet_left"))
        .unwrap();
    let rp = br
        .iter()
        .find(|b| b.name.as_deref() == Some("br_parapet_right"))
        .unwrap();
    assert!(rp.bounds().unwrap().min.x - lp.bounds().unwrap().max.x >= 256.0 - 1e-4);

    assert_sym(&blocks_with_prefix(h.map(), "bk_"), false);
    assert_eq!(ent_named(h.map(), "bk_light").classname, "light");

    let rw = blocks_with_prefix(h.map(), "rw_");
    assert_sym(&rw, false);
    assert!(
        rw.iter()
            .filter(|b| b.name.as_deref().is_some_and(|n| n.contains("_buttress_")))
            .count()
            >= 2
    );
}

#[test]
fn blast_gate_has_vis_collar_locked_doors_valid_relay_and_undo_determinism() {
    let batch = vec![
        recipe_cmd(
            Some("gate_a"),
            BuildRecipeKind::MountainTunnelBlastGate,
            [512.0, -256.0, 64.0],
            90.0,
            [Some(128.0), Some(128.0), Some(128.0)],
        ),
        recipe_cmd(
            None,
            BuildRecipeKind::MountainTunnelBlastGate,
            [-1024.0, 0.0, 0.0],
            0.0,
            [None, None, None],
        ),
    ];

    let h0 = History::new(Map::new());
    let (h1, _) = h0.apply(&batch).unwrap();
    let (h1_rep, _) = History::new(Map::new()).apply(&batch).unwrap();
    assert_eq!(
        canonical_map_hash(h1.map()),
        canonical_map_hash(h1_rep.map())
    );
    assert_all_valid(h1.map());

    let collar = blocks_with_prefix(h1.map(), "gate_a_seal_");
    assert_eq!(collar.len(), 4);
    assert!(collar.iter().all(|b| is_pure(b, NODRAW)));

    let left = ent_named(h1.map(), "gate_a_door_left");
    let right = ent_named(h1.map(), "gate_a_door_right");
    for d in [left, right] {
        assert_eq!(d.classname, "func_door");
        assert_eq!(
            d.properties.get("spawnflags").map(String::as_str),
            Some("2048")
        );
        assert_eq!(d.properties.get("wait").map(String::as_str), Some("-1"));
        assert_eq!(d.properties.get("speed").map(String::as_str), Some("90"));
        assert_eq!(d.properties.get("lip").map(String::as_str), Some("16"));
        assert!(is_pure(&d.blocks[0], METAL_WALL));
    }
    assert_eq!(
        left.properties.get("movedir").map(String::as_str),
        Some("0 270 0")
    );
    assert_eq!(
        right.properties.get("movedir").map(String::as_str),
        Some("0 90 0")
    );
    let gap = right.blocks[0].bounds().unwrap().min.y - left.blocks[0].bounds().unwrap().max.y;
    assert!(approx(gap, 2.0), "expected 2 HU seam, got {gap}");

    let relays: Vec<_> = h1
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "logic_relay")
        .collect();
    assert_eq!(relays.len(), 2);
    for relay in relays {
        assert_eq!(relay.connections.len(), 4);
        for conn in &relay.connections {
            assert_eq!(conn.output, "OnTrigger");
            assert!(
                h1.map().entities.iter().any(|e| e
                    .properties
                    .get("targetname")
                    .map(String::as_str)
                    == Some(&conn.target))
            );
        }
        assert!(
            relay
                .connections
                .iter()
                .any(|c| c.input == "Unlock" && approx(c.delay, 0.0))
        );
        assert!(
            relay
                .connections
                .iter()
                .any(|c| c.input == "Open" && approx(c.delay, 0.05))
        );
    }
    assert_eq!(
        ent_named(h1.map(), "gate_a_portal_light").classname,
        "light_spot"
    );
    assert_eq!(
        h1.map()
            .entities
            .iter()
            .filter(|e| e.classname == "env_sprite"
                && e.name
                    .as_deref()
                    .is_some_and(|n| n.starts_with("gate_a_beacon_")))
            .count(),
        2
    );

    let h_undo = h1.undo().unwrap();
    assert_eq!(
        canonical_map_hash(h_undo.map()),
        canonical_map_hash(h0.map())
    );
    assert_eq!(
        canonical_map_hash(h_undo.redo().unwrap().map()),
        canonical_map_hash(h1.map())
    );
}
