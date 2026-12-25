use std::collections::BTreeSet;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity, Map, sample_displacement_height_at};

use crate::tests_disp::{assert_seam_closed, build_tile_grid, stroke};
use crate::{
    Command, History, PositionSpec, SculptBrushKind, SculptStrokeSpec, canonical_map_hash,
    has_backside_nodraw_seal, is_cave_seal_block, is_foundation_block,
};

#[test]
fn paint_alpha_and_multi_biome_stitch_alphas_skip_reground_and_undo() {
    let mut map = build_tile_grid(2, 1, 256.0, 3);
    map.entities
        .push(Entity::point("prop_seam", "prop_static").with_property("origin", "256 128 0"));
    let h0 = History::new(map);
    let hash0 = canonical_map_hash(h0.map());

    let paint = Command::SculptDisplacement {
        stroke: SculptStrokeSpec {
            brush: SculptBrushKind::PaintAlpha,
            samples: vec![[240.0, 128.0, 0.0]],
            radius_hu: 96.0,
            strength_hu: 64.0,
            falloff: 0.5,
            target_z: None,
            target_ids: vec!["t_00_00".to_string()],
            brush_normal: None,
            target_alpha: Some(200.0),
            biome_slope_deg: None,
        },
        auto_stitch: true,
        reground_entities: true,
    };
    let (h1, out1) = h0.apply(&[paint]).unwrap();
    assert!(out1.modified_ids.contains(&"t_00_00".to_string()));
    assert!(out1.modified_ids.contains(&"t_00_01".to_string()));
    assert!(!out1.modified_ids.contains(&"prop_seam".to_string()));
    let a_left = h1.map().blocks[0].faces[5]
        .displacement
        .as_ref()
        .unwrap()
        .alphas[4 * 9 + 8];
    let a_right = h1.map().blocks[1].faces[5]
        .displacement
        .as_ref()
        .unwrap()
        .alphas[4 * 9];
    assert!(a_left > 1.0 && (a_left - a_right).abs() < 1e-3);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);

    let (h2, _) = h0
        .apply(&[stroke(
            SculptBrushKind::Ramp,
            vec![[64.0, 128.0, 0.0], [224.0, 128.0, 160.0]],
            140.0,
            64.0,
            None,
        )])
        .unwrap();
    let (h3, out3) = h2
        .apply(&[Command::SculptDisplacement {
            stroke: SculptStrokeSpec {
                brush: SculptBrushKind::MultiBiome,
                samples: vec![[160.0, 128.0, 80.0]],
                radius_hu: 200.0,
                strength_hu: 64.0,
                falloff: 0.4,
                target_z: None,
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: Some(25.0),
            },
            auto_stitch: true,
            reground_entities: true,
        }])
        .unwrap();
    assert!(out3.modified_ids.contains(&"t_00_00".to_string()));
    let alphas = &h3.map().blocks[0].faces[5]
        .displacement
        .as_ref()
        .unwrap()
        .alphas;
    assert!(alphas.iter().copied().fold(0.0_f32, f32::max) > 100.0);
    assert_eq!(
        canonical_map_hash(h3.undo().unwrap().map()),
        canonical_map_hash(h2.map())
    );

    for bad in [
        (Some([0.0, 0.0, 0.0]), None, None),
        (None, Some(f32::NAN), None),
        (None, None, Some(0.5)),
        (None, None, Some(90.0)),
    ] {
        assert!(
            h0.apply(&[Command::SculptDisplacement {
                stroke: SculptStrokeSpec {
                    brush: SculptBrushKind::CaveCarve,
                    samples: vec![[128.0, 128.0, 0.0]],
                    radius_hu: 64.0,
                    strength_hu: 16.0,
                    falloff: 0.5,
                    target_z: None,
                    target_ids: Vec::new(),
                    brush_normal: bad.0,
                    target_alpha: bad.1,
                    biome_slope_deg: bad.2,
                },
                auto_stitch: true,
                reground_entities: false,
            }])
            .is_err()
        );
    }
}

#[test]
fn cave_shell_carve_seal_idempotency_serde_defaults_and_undo() {
    let cave_json: Command =
        serde_json::from_str(r#"{"cmd":"create_cave_shell","origin":[0,0,160]}"#).unwrap();
    assert_eq!(
        cave_json,
        Command::CreateCaveShell {
            name: None,
            origin: PositionSpec::absolute(0.0, 0.0, 160.0),
            size: [512.0, 512.0, 320.0],
            wall_thickness: 32.0,
            material: None,
            open_south: true,
        }
    );
    let seal_json: Command =
        serde_json::from_str(r#"{"cmd":"seal_displacement_backsides"}"#).unwrap();
    assert_eq!(
        seal_json,
        Command::SealDisplacementBacksides {
            targets: Vec::new(),
            thickness_hu: 32.0,
            margin_hu: 16.0,
        }
    );
    let down_json: Command =
        serde_json::from_str(r#"{"cmd":"downgrade_displacement_power"}"#).unwrap();
    assert_eq!(
        down_json,
        Command::DowngradeDisplacementPower {
            targets: Vec::new()
        }
    );

    let h0 = History::new(Map::new());
    let hash0 = canonical_map_hash(h0.map());
    let cave_cmd = Command::CreateCaveShell {
        name: Some("grotto".to_string()),
        origin: PositionSpec::absolute(0.0, 0.0, 160.0),
        size: [512.0, 512.0, 320.0],
        wall_thickness: 32.0,
        material: None,
        open_south: true,
    };
    assert!(
        h0.apply(&[Command::CreateCaveShell {
            name: None,
            origin: PositionSpec::absolute(0.0, 0.0, 0.0),
            size: [64.0, 512.0, 320.0],
            wall_thickness: 32.0,
            material: None,
            open_south: true,
        }])
        .is_err()
    );
    let (h1, out1) = h0.apply(&[cave_cmd]).unwrap();
    assert_eq!(out1.created_ids.len(), 10);
    assert_eq!(
        h1.map()
            .blocks
            .iter()
            .filter(|b| is_cave_seal_block(b))
            .count(),
        5
    );
    assert!(
        h1.map()
            .blocks
            .iter()
            .filter(|b| !is_cave_seal_block(b))
            .all(|b| has_backside_nodraw_seal(&h1.map().blocks, b))
    );
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);

    let north_id = h1
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("grotto.north"))
        .unwrap()
        .id
        .clone();
    let (h2, out2) = h1
        .apply(&[Command::SculptDisplacement {
            stroke: SculptStrokeSpec {
                brush: SculptBrushKind::CaveCarve,
                samples: vec![[0.0, 256.0, 160.0]],
                radius_hu: 160.0,
                strength_hu: 48.0,
                falloff: 0.5,
                target_z: None,
                target_ids: vec![north_id.clone()],
                brush_normal: Some([0.0, -1.0, 0.0]),
                target_alpha: None,
                biome_slope_deg: None,
            },
            auto_stitch: true,
            reground_entities: true,
        }])
        .unwrap();
    assert!(out2.modified_ids.contains(&north_id));
    assert_eq!(
        canonical_map_hash(h2.undo().unwrap().map()),
        canonical_map_hash(h1.map())
    );

    assert!(
        h2.apply(&[Command::SealDisplacementBacksides {
            targets: Vec::new(),
            thickness_hu: 8.0,
            margin_hu: 16.0,
        }])
        .is_err()
    );
    assert!(
        h2.apply(&[Command::SealDisplacementBacksides {
            targets: Vec::new(),
            thickness_hu: 32.0,
            margin_hu: -1.0,
        }])
        .is_err()
    );
    let seal_cmd = Command::SealDisplacementBacksides {
        targets: Vec::new(),
        thickness_hu: 32.0,
        margin_hu: 16.0,
    };
    let (h3, out3) = h2.apply(std::slice::from_ref(&seal_cmd)).unwrap();
    assert_eq!(out3.deleted_ids.len(), 5);
    let seals_r1: BTreeSet<_> = h3
        .map()
        .blocks
        .iter()
        .filter(|b| is_cave_seal_block(b))
        .map(|b| b.id.clone())
        .collect();
    assert!(
        h3.map()
            .blocks
            .iter()
            .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
            .all(|b| has_backside_nodraw_seal(&h3.map().blocks, b))
    );
    let (h4, out4) = h3.apply(&[seal_cmd]).unwrap();
    assert_eq!(
        out4.deleted_ids.iter().cloned().collect::<BTreeSet<_>>(),
        seals_r1
    );
    assert_eq!(
        h4.map()
            .blocks
            .iter()
            .filter(|b| is_cave_seal_block(b))
            .count(),
        seals_r1.len()
    );
    assert_eq!(
        canonical_map_hash(h4.undo().unwrap().map()),
        canonical_map_hash(h3.map())
    );
}

#[test]
fn downgrade_displacement_power_converts_power4_stitches_and_undoes() {
    let mut map = build_tile_grid(2, 1, 256.0, 3);
    let mut p4 = DisplacementGrid::flat(4, [0.0, 0.0, 0.0]).unwrap();
    p4.distances[8 * 17 + 8] = 48.0;
    p4.distances[8 * 17 + 16] = 24.0;
    p4.alphas[8 * 17 + 8] = 180.0;
    map.blocks[0].faces[5].displacement = Some(Arc::new(p4));
    let h0 = History::new(map);
    let hash0 = canonical_map_hash(h0.map());

    let (h1, out1) = h0
        .apply(&[Command::DowngradeDisplacementPower {
            targets: Vec::new(),
        }])
        .unwrap();
    assert!(out1.modified_ids.contains(&"t_00_00".to_string()));
    let d0 = h1.map().blocks[0].faces[5].displacement.as_ref().unwrap();
    assert_eq!((d0.power, d0.vertex_count()), (3, 81));
    assert!((d0.distances[4 * 9 + 4] - 48.0).abs() < 1e-6);
    assert!((d0.alphas[4 * 9 + 4] - 180.0).abs() < 1e-3);
    assert_seam_closed(h1.map(), 256.0, 128.0, &["t_00_00", "t_00_01"]);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);
}

#[test]
fn stitch_terrain_to_structures_adds_foundations_idempotently_and_undoes() {
    let default_cmd: Command =
        serde_json::from_str(r#"{"cmd":"stitch_terrain_to_structures"}"#).unwrap();
    assert_eq!(
        default_cmd,
        Command::StitchTerrainToStructures {
            structure_ids: Vec::new(),
            collar_width_hu: 128.0,
            add_foundations: true,
            blend_collar_alpha: true,
            foundation_material: None,
        }
    );

    let mut map = build_tile_grid(4, 4, 256.0, 3);
    for b in &mut map.blocks {
        let disp = Arc::make_mut(b.faces[5].displacement.as_mut().unwrap());
        let x0 = disp.start_pos[0];
        for row in 0..9 {
            for col in 0..9 {
                let wx = x0 + (col as f64 / 8.0) * 256.0;
                disp.distances[row * 9 + col] = (wx - 512.0) * 0.25;
            }
        }
    }
    let bunker = Block::from_aabb(
        "bunker_1",
        DVec3::new(384.0, 384.0, 0.0),
        DVec3::new(640.0, 640.0, 128.0),
        "CONCRETE/CONCRETEWALL001A",
    )
    .unwrap();
    let mut bunker = bunker;
    bunker.name = Some("west_bunker".to_string());
    map.blocks.push(bunker);

    let h0 = History::new(map);
    let hash0 = canonical_map_hash(h0.map());

    for bad_collar in [0.0, 15.9, 1024.1, -64.0, f64::NAN, f64::INFINITY] {
        assert!(
            h0.apply(&[Command::StitchTerrainToStructures {
                structure_ids: Vec::new(),
                collar_width_hu: bad_collar,
                add_foundations: true,
                blend_collar_alpha: true,
                foundation_material: None,
            }])
            .is_err()
        );
    }
    let (_, empty_out) = History::new(Map::new())
        .apply(std::slice::from_ref(&default_cmd))
        .unwrap();
    assert!(empty_out.created_ids.is_empty());
    assert!(empty_out.deleted_ids.is_empty());
    assert!(empty_out.modified_ids.is_empty());

    let cmd = Command::StitchTerrainToStructures {
        structure_ids: vec!["west_bunker".to_string()],
        collar_width_hu: 128.0,
        add_foundations: true,
        blend_collar_alpha: true,
        foundation_material: Some("CONCRETE/CONCRETEWALL004A".to_string()),
    };
    let (h1, out1) = h0.apply(std::slice::from_ref(&cmd)).unwrap();
    let foundations_r1: Vec<&Block> = h1
        .map()
        .blocks
        .iter()
        .filter(|b| is_foundation_block(b))
        .collect();
    assert_eq!(foundations_r1.len(), 1);
    let f1 = foundations_r1[0];
    assert_eq!(f1.name.as_deref(), Some("foundation_bunker_1"));
    assert_eq!(f1.faces[0].material, "CONCRETE/CONCRETEWALL004A");
    assert!(out1.created_ids.contains(&f1.id));
    assert!(out1.deleted_ids.is_empty());
    assert!(!out1.modified_ids.is_empty());
    let fb = f1.bounds().unwrap();
    for coord in [fb.min.x, fb.min.y, fb.min.z, fb.max.x, fb.max.y] {
        assert!((coord / 16.0 - (coord / 16.0).round()).abs() < 1e-6);
    }
    assert!(fb.min.z <= -64.0);
    assert!((fb.max.z - 0.0).abs() < 1e-6);

    for sx in [416.0, 512.0, 608.0] {
        for sy in [416.0, 512.0, 608.0] {
            let z = sample_displacement_height_at(&h1.map().blocks, sx, sy, None).unwrap();
            assert!(
                z <= 1e-4,
                "terrain protrudes into bunker interior at ({sx}, {sy}): z={z}"
            );
        }
    }
    let max_alpha = h1
        .map()
        .blocks
        .iter()
        .flat_map(|b| b.faces.iter())
        .filter_map(|f| f.displacement.as_ref())
        .flat_map(|d| d.alphas.iter().copied())
        .fold(0.0_f32, f32::max);
    assert!(
        max_alpha > 100.0,
        "expected elevated collar alpha, got {max_alpha}"
    );
    assert_seam_closed(
        h1.map(),
        512.0,
        512.0,
        &["t_01_01", "t_01_02", "t_02_01", "t_02_02"],
    );
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);

    let hash1 = canonical_map_hash(h1.map());
    let f1_id = f1.id.clone();
    let (h2, out2) = h1.apply(&[cmd]).unwrap();
    assert_eq!(out2.deleted_ids, vec![f1_id]);
    assert_eq!(
        h2.map()
            .blocks
            .iter()
            .filter(|b| is_foundation_block(b))
            .count(),
        1
    );
    assert_eq!(canonical_map_hash(h2.undo().unwrap().map()), hash1);
}
