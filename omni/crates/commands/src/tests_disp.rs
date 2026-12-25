use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use glam::DVec3;
use omni_map::{Block, DisplacementGrid, Entity, Map, sample_displacement_height_at};

use crate::{
    BlockSpec, Command, History, PositionSpec, SculptBrushKind, SculptStrokeSpec,
    canonical_map_hash,
};

pub(super) fn build_tile_grid(cols: usize, rows: usize, tile_hu: f64, power: u8) -> Map {
    let mut map = Map::new();
    for r in 0..rows {
        for c in 0..cols {
            let (x0, y0) = (c as f64 * tile_hu, r as f64 * tile_hu);
            let id = format!("t_{r:02}_{c:02}");
            let mut b = Block::from_aabb(
                id,
                DVec3::new(x0, y0, -64.0),
                DVec3::new(x0 + tile_hu, y0 + tile_hu, 0.0),
                "NATURE/GRASS",
            )
            .unwrap();
            b.faces[5].displacement = Some(Arc::new(
                DisplacementGrid::flat(power, [x0, y0, 0.0]).unwrap(),
            ));
            map.blocks.push(b);
        }
    }
    map
}

fn disp_ptrs(map: &Map) -> BTreeMap<String, usize> {
    map.blocks
        .iter()
        .filter_map(|b| {
            b.faces
                .iter()
                .find_map(|f| f.displacement.as_ref())
                .map(|a| (b.id.clone(), Arc::as_ptr(a) as usize))
        })
        .collect()
}

pub(super) fn stroke(
    brush: SculptBrushKind,
    samples: Vec<[f64; 3]>,
    radius_hu: f64,
    strength_hu: f64,
    target_z: Option<f64>,
) -> Command {
    Command::SculptDisplacement {
        stroke: SculptStrokeSpec {
            brush,
            samples,
            radius_hu,
            strength_hu,
            falloff: 0.6,
            target_z,
            target_ids: Vec::new(),
            brush_normal: None,
            target_alpha: None,
            biome_slope_deg: None,
        },
        auto_stitch: true,
        reground_entities: true,
    }
}

pub(super) fn assert_seam_closed(map: &Map, x: f64, y: f64, ids: &[&str]) {
    let heights: Vec<f64> = ids
        .iter()
        .map(|id| {
            let only = BTreeSet::from([(*id).to_string()]);
            sample_displacement_height_at(&map.blocks, x, y, Some(&only)).expect("seam sample")
        })
        .collect();
    for z in &heights {
        assert!(
            (z - heights[0]).abs() < 1e-3,
            "seam crack at ({x}, {y}): {heights:?}"
        );
    }
}

#[test]
fn create_displacement_nodraws_sides_rejects_power4_and_brush_entities_and_undoes() {
    let (h1, out1) = History::new(Map::new())
        .apply(&[
            Command::Block {
                name: Some("ground".to_string()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, -64.0),
                    size: [256.0, 256.0, 64.0],
                    material: Some("NATURE/GRASS".to_string()),
                },
            },
            Command::Object {
                name: Some("detail".to_string()),
                classname: "func_detail".to_string(),
                origin: None,
                properties: BTreeMap::new(),
                blocks: vec![BlockSpec::Box {
                    origin: PositionSpec::absolute(512.0, 0.0, -64.0),
                    size: [128.0, 128.0, 64.0],
                    material: Some("DEV/DEV_MEASUREWALL01A".to_string()),
                }],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .unwrap();
    let (ground_id, detail_id) = (out1.created_ids[0].clone(), out1.created_ids[1].clone());
    let detail_child = h1.map().entities[0].blocks[0].id.clone();
    let hash1 = canonical_map_hash(h1.map());

    for bad_power in [0, 1, 4, 5] {
        let err = h1
            .apply(&[Command::CreateDisplacement {
                targets: vec![ground_id.clone()],
                face_indices: Vec::new(),
                power: bad_power,
            }])
            .unwrap_err();
        assert!(err.to_string().contains("Power 2 or 3"));
    }
    for bad_target in [detail_id, detail_child] {
        let err = h1
            .apply(&[Command::CreateDisplacement {
                targets: vec![bad_target],
                face_indices: Vec::new(),
                power: 3,
            }])
            .unwrap_err();
        assert!(err.to_string().contains("worldspawn"));
    }

    let (h2, out2) = h1
        .apply(&[Command::CreateDisplacement {
            targets: vec![ground_id.clone()],
            face_indices: Vec::new(),
            power: 3,
        }])
        .unwrap();
    assert_eq!(out2.modified_ids, vec![ground_id.clone()]);
    let block = h2.map().blocks.iter().find(|b| b.id == ground_id).unwrap();
    assert_eq!(
        block
            .faces
            .iter()
            .filter(|f| f.displacement.is_some())
            .count(),
        1
    );
    let top = block.faces.iter().find(|f| f.plane.normal.z > 0.9).unwrap();
    assert_eq!(top.displacement.as_ref().unwrap().power, 3);
    assert!(
        block
            .faces
            .iter()
            .filter(|f| f.displacement.is_none())
            .all(|f| f.material == "TOOLS/TOOLSNODRAW")
    );
    assert_eq!(canonical_map_hash(h2.undo().unwrap().map()), hash1);
}

#[test]
fn sculpt_brushes_stitch_seams_reground_ground_props_only_and_undo_atomically() {
    let mut map = build_tile_grid(2, 2, 256.0, 3);
    map.entities
        .push(Entity::point("prop_ground", "prop_static").with_property("origin", "256 256 2"));
    map.entities
        .push(Entity::point("light_sky", "light").with_property("origin", "256 256 180"));
    let h0 = History::new(map);
    let hash0 = canonical_map_hash(h0.map());

    let (h1, out1) = h0
        .apply(&[stroke(
            SculptBrushKind::Raise,
            vec![[256.0, 256.0, 0.0]],
            180.0,
            48.0,
            None,
        )])
        .unwrap();
    assert!(out1.modified_ids.contains(&"prop_ground".to_string()));
    assert!(!out1.modified_ids.contains(&"light_sky".to_string()));
    assert_seam_closed(
        h1.map(),
        256.0,
        256.0,
        &["t_00_00", "t_00_01", "t_01_00", "t_01_01"],
    );
    let corner_z = sample_displacement_height_at(&h1.map().blocks, 256.0, 256.0, None).unwrap();
    assert!(corner_z > 40.0);
    let prop_z = h1
        .map()
        .entities
        .iter()
        .find(|e| e.id == "prop_ground")
        .unwrap()
        .origin()
        .unwrap()
        .z;
    let sky_z = h1
        .map()
        .entities
        .iter()
        .find(|e| e.id == "light_sky")
        .unwrap()
        .origin()
        .unwrap()
        .z;
    assert!((prop_z - (2.0 + corner_z)).abs() < 1e-3);
    assert!((sky_z - 180.0).abs() < 1e-6);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);

    let mut h = h1;
    for cmd in [
        stroke(
            SculptBrushKind::Flatten,
            vec![[256.0, 256.0, 24.0]],
            160.0,
            48.0,
            Some(24.0),
        ),
        stroke(
            SculptBrushKind::Ramp,
            vec![[128.0, 256.0, 0.0], [384.0, 256.0, 64.0]],
            120.0,
            48.0,
            None,
        ),
        stroke(
            SculptBrushKind::Cliff,
            vec![[256.0, 256.0, 32.0]],
            140.0,
            32.0,
            Some(32.0),
        ),
        stroke(
            SculptBrushKind::Smooth,
            vec![[256.0, 256.0, 32.0]],
            160.0,
            32.0,
            None,
        ),
    ] {
        let (next, _) = h.apply(&[cmd]).unwrap();
        assert_seam_closed(
            next.map(),
            256.0,
            256.0,
            &["t_00_00", "t_00_01", "t_01_00", "t_01_01"],
        );
        h = next;
    }

    let before_err = canonical_map_hash(h.map());
    assert!(
        h.apply(&[stroke(SculptBrushKind::Raise, Vec::new(), 64.0, 16.0, None)])
            .is_err()
    );
    assert!(
        h.apply(&[stroke(
            SculptBrushKind::Raise,
            vec![[0.0, 0.0, 0.0]],
            0.0,
            16.0,
            None
        )])
        .is_err()
    );
    assert_eq!(canonical_map_hash(h.map()), before_err);
}

#[test]
fn subdivide_upgrades_power2_to_power3_and_stitches_seams() {
    let mut map = build_tile_grid(2, 1, 256.0, 2);
    let mut right = (**map.blocks[1].faces[5].displacement.as_ref().unwrap()).clone();
    right.distances[0] = 32.0;
    map.blocks[1].faces[5].displacement = Some(Arc::new(right));
    let h0 = History::new(map);
    let hash0 = canonical_map_hash(h0.map());

    let (h1, _) = h0
        .apply(&[Command::SubdivideDisplacement {
            targets: vec!["t_00_00".to_string(), "t_00_01".to_string()],
            upgrade_power_2_to_3: true,
            auto_stitch: true,
            reground_entities: false,
        }])
        .unwrap();
    for b in &h1.map().blocks {
        let d = b.faces[5].displacement.as_ref().unwrap();
        assert_eq!((d.power, d.vertex_count()), (3, 81));
    }
    assert_seam_closed(h1.map(), 256.0, 0.0, &["t_00_00", "t_00_01"]);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);

    let (h2, out2) = h0
        .apply(&[Command::StitchDisplacements {
            targets: Vec::new(),
        }])
        .unwrap();
    assert!(!out2.modified_ids.is_empty());
    assert_seam_closed(h2.map(), 256.0, 0.0, &["t_00_00", "t_00_01"]);
}

#[test]
fn cow_stress_900_displacements_100_strokes_and_dedup_history_roundtrip() {
    let map = build_tile_grid(30, 30, 256.0, 3);
    assert_eq!(map.blocks.len(), 900);
    let h0 = History::new(map);
    let hash0 = canonical_map_hash(h0.map());
    let ptrs0 = disp_ptrs(h0.map());

    let start = Instant::now();
    let mut h = h0.clone();
    for step in 0..100usize {
        let cx = 512.0 + ((step % 5) as f64 - 2.0) * 48.0;
        let cy = 512.0 + (((step / 5) % 5) as f64 - 2.0) * 48.0;
        let (next, _) = h
            .apply(&[Command::SculptDisplacement {
                stroke: SculptStrokeSpec {
                    brush: SculptBrushKind::Raise,
                    samples: vec![[cx, cy, 0.0]],
                    radius_hu: 200.0,
                    strength_hu: 4.0,
                    falloff: 0.7,
                    target_z: None,
                    target_ids: Vec::new(),
                    brush_normal: None,
                    target_alpha: None,
                    biome_slope_deg: None,
                },
                auto_stitch: true,
                reground_entities: false,
            }])
            .unwrap();
        h = next;
    }
    let elapsed = start.elapsed();
    assert!(
        cfg!(ci) || elapsed.as_secs_f64() < 2.0,
        "900x100 took {:.3}s",
        elapsed.as_secs_f64()
    );

    let ptrs100 = disp_ptrs(h.map());
    let shared = ptrs0
        .iter()
        .filter(|(id, p)| ptrs100.get(*id) == Some(*p))
        .count();
    assert!(shared > 800, "shared={shared}/900");

    let mut cur = h.clone();
    for _ in 0..100 {
        cur = cur.undo().unwrap();
    }
    assert_eq!(canonical_map_hash(cur.map()), hash0);

    let encoded = serde_json::to_string(&h).unwrap();
    let pool_len = serde_json::from_str::<serde_json::Value>(&encoded).unwrap()["disp_pool"]
        .as_array()
        .unwrap()
        .len();
    assert!(pool_len < 2_500, "pool_len={pool_len}");
    let restored: History = serde_json::from_str(&encoded).unwrap();
    assert_eq!(
        canonical_map_hash(restored.map()),
        canonical_map_hash(h.map())
    );
    assert_eq!(
        canonical_map_hash(restored.undo().unwrap().map()),
        canonical_map_hash(h.undo().unwrap().map())
    );
}
