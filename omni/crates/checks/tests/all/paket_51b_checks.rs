//! Paket 5.1b checks: Power-4 qhull downgrade fix, spike/foldback detection, and cave seals.

use std::sync::Arc;

use glam::DVec3;
use omni_checks::{CheckCategory, Severity, SuggestedFix, run_all_checks};
use omni_map::{
    Block, DisplacementGrid, Entity, Map, build_cave_shell_blocks, create_displacement_on_block,
    downgrade_power4_blocks_to_3, seal_displacement_backsides,
};

fn room() -> Map {
    Map::sealed_test_room().unwrap()
}

fn face_for(blk: &Block, normal: DVec3) -> usize {
    blk.faces
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.plane
                .normal
                .dot(normal)
                .total_cmp(&b.plane.normal.dot(normal))
        })
        .unwrap()
        .0
}

fn disp_block(id: &str, lo: [f64; 3], hi: [f64; 3], normal: DVec3, power: u8) -> Block {
    let (min, max) = (DVec3::from_array(lo), DVec3::from_array(hi));
    let mut blk = Block::from_aabb(id, min, max, "NATURE/BLENDGRASSDIRT001A").unwrap();
    let fi = face_for(&blk, normal);
    create_displacement_on_block(&mut blk, &[fi], power).unwrap();
    blk
}

fn find<'a>(report: &'a omni_checks::CheckReport, code: &str) -> &'a omni_checks::CheckFinding {
    report
        .findings
        .iter()
        .find(|f| f.code == code)
        .unwrap_or_else(|| panic!("missing {code} in {:#?}", report.findings))
}

#[test]
fn power4_risk_attaches_downgrade_fix_for_worldspawn_only_and_clears_after_fix() {
    let mut map = room();
    map.blocks.push(disp_block(
        "world_p4",
        [0.0, 0.0, 0.0],
        [128.0, 128.0, 32.0],
        DVec3::Z,
        4,
    ));
    let ent_blk = disp_block(
        "ent_p4",
        [160.0, 0.0, 0.0],
        [288.0, 128.0, 32.0],
        DVec3::Z,
        4,
    );
    map.entities
        .push(Entity::brush("detail_p4", "func_detail", vec![ent_blk]));

    let report = run_all_checks(&map);
    let f = find(&report, "disp_power4_risk");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Warning, CheckCategory::SourceBudgets)
    );
    assert_eq!(f.target_ids, ["world_p4", "ent_p4"]);
    assert_eq!(
        f.fix,
        Some(SuggestedFix::DowngradeDisplacementPower {
            block_ids: vec!["world_p4".to_owned()],
        })
    );
    assert!(f.message_en.contains("qhull") && f.message_en.contains("Power 3"));
    assert!(f.message_de.contains("qhull") && f.message_de.contains("Power 3"));

    downgrade_power4_blocks_to_3(&mut map.blocks, &["world_p4".to_owned()]);
    let rem = run_all_checks(&map);
    let f2 = find(&rem, "disp_power4_risk");
    assert_eq!(
        (f2.target_ids.as_slice(), &f2.fix),
        (&["ent_p4".to_owned()][..], &None)
    );
}

#[test]
fn qhull_geometry_risk_detects_extreme_spike_and_foldback_triangles() {
    let mut spike_map = room();
    let mut spike_blk = disp_block(
        "spike_disp",
        [0.0, 0.0, 0.0],
        [128.0, 128.0, 32.0],
        DVec3::Z,
        2,
    );
    let sfi = face_for(&spike_blk, DVec3::Z);
    let sg = Arc::make_mut(spike_blk.faces[sfi].displacement.as_mut().unwrap());
    let sidx = sg.idx(2, 2);
    sg.normals[sidx] = [0.0, 0.0, 1.0];
    sg.distances[sidx] = 2500.0;
    spike_map.blocks.push(spike_blk);

    let sf_report = run_all_checks(&spike_map);
    let sf = find(&sf_report, "disp_qhull_geometry_risk");
    assert_eq!(
        (sf.severity, sf.category),
        (Severity::Warning, CheckCategory::SourceBudgets)
    );
    assert_eq!(sf.target_ids, ["spike_disp"]);
    assert!(sf.message_en.contains("2500 HU") && sf.message_de.contains("2500 HU"));

    let mut fold_map = room();
    let mut fold_blk = disp_block(
        "fold_disp",
        [0.0, 0.0, 0.0],
        [64.0, 64.0, 32.0],
        DVec3::Z,
        2,
    );
    let ffi = face_for(&fold_blk, DVec3::Z);
    let fg = Arc::make_mut(fold_blk.faces[ffi].displacement.as_mut().unwrap());
    let fidx = fg.idx(2, 2);
    fg.offsets[fidx] = [48.0, 0.0, 0.0];
    fold_map.blocks.push(fold_blk);

    let ff_report = run_all_checks(&fold_map);
    let ff = find(&ff_report, "disp_qhull_geometry_risk");
    assert_eq!(
        (ff.severity, ff.category),
        (Severity::Warning, CheckCategory::SourceBudgets)
    );
    assert_eq!(ff.target_ids, ["fold_disp"]);
    assert!(ff.message_en.contains("inverted") && ff.message_de.contains("umgefaltete"));
}

#[test]
fn unsealed_cave_wall_and_cave_shell_round_trip() {
    let mut map = room();
    let cave = build_cave_shell_blocks(
        DVec3::new(0.0, 0.0, 256.0),
        [512.0, 512.0, 320.0],
        32.0,
        "NATURE/ROCKWALL001A",
        true,
    )
    .unwrap();
    map.blocks.extend(cave);

    let intact = run_all_checks(&map);
    assert!(
        !intact
            .findings
            .iter()
            .any(|f| f.code == "unsealed_cave_displacement")
    );

    map.blocks.retain(|b| b.id != "cave_seal_cave_disp_west");
    let unsealed = run_all_checks(&map);
    let f = find(&unsealed, "unsealed_cave_displacement");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Warning, CheckCategory::LeakRadar)
    );
    assert_eq!(f.target_ids, ["cave_disp_west"]);
    assert_eq!(
        f.fix,
        Some(SuggestedFix::SealDisplacementBacksides {
            block_ids: vec!["cave_disp_west".to_owned()],
        })
    );
    assert!(f.message_en.contains("TOOLSNODRAW") && f.message_de.contains("TOOLSNODRAW"));

    let seals =
        seal_displacement_backsides(&map.blocks, &["cave_disp_west".to_owned()], 32.0, 16.0);
    assert!(!seals.is_empty());
    map.blocks.extend(seals);

    let resealed = run_all_checks(&map);
    assert!(
        !resealed
            .findings
            .iter()
            .any(|f| f.code == "unsealed_cave_displacement")
    );
}

#[test]
fn open_sky_ground_stays_clean_while_void_puncturing_pit_warns() {
    let mut map = room();
    let mut ground = disp_block(
        "alpine_ground",
        [0.0, 0.0, 0.0],
        [320.0, 224.0, 32.0],
        DVec3::Z,
        3,
    );
    let fi = face_for(&ground, DVec3::Z);
    let g = Arc::make_mut(ground.faces[fi].displacement.as_mut().unwrap());
    let side = g.side();
    let mut heights = vec![32.0; side * side];
    for r in 0..side {
        for c in 0..side {
            let d = ((r as f64) - 4.0).abs() + ((c as f64) - 4.0).abs();
            heights[r * side + c] = 16.0 + (8.0 - d).max(0.0) * 16.0;
        }
    }
    *g =
        DisplacementGrid::from_height_grid(3, g.start_pos, 32.0, &heights, &vec![0.0; side * side])
            .unwrap();
    map.blocks.push(ground);

    let clean = run_all_checks(&map);
    for code in [
        "unsealed_cave_displacement",
        "disp_power4_risk",
        "disp_qhull_geometry_risk",
    ] {
        assert!(
            !clean.findings.iter().any(|f| f.code == code),
            "unexpected {code}: {:#?}",
            clean.findings
        );
    }

    // Carve pit to z = -64 HU (> 16 HU below structural floor min.z = -16 HU).
    let blk = map
        .blocks
        .iter_mut()
        .find(|b| b.id == "alpine_ground")
        .unwrap();
    let pg = Arc::make_mut(blk.faces[fi].displacement.as_mut().unwrap());
    let center = pg.idx(4, 4);
    pg.normals[center] = [0.0, 0.0, -1.0];
    pg.distances[center] = 96.0;

    let punctured = run_all_checks(&map);
    let f = find(&punctured, "unsealed_cave_displacement");
    assert_eq!(f.target_ids, ["alpine_ground"]);
    assert_eq!(
        f.fix,
        Some(SuggestedFix::SealDisplacementBacksides {
            block_ids: vec!["alpine_ground".to_owned()],
        })
    );
}

#[test]
fn small_building_on_open_sky_terrain_causes_no_false_positive_cave_warning() {
    let mut map = Map::new();
    // Large open-sky horizontal terrain with NO skybox shell yet, plus one small pillar brush.
    let ground = disp_block(
        "open_ground",
        [-1024.0, -1024.0, -32.0],
        [1024.0, 1024.0, 0.0],
        DVec3::Z,
        3,
    );
    let pillar = Block::from_aabb(
        "small_pillar",
        DVec3::new(-64.0, -64.0, 0.0),
        DVec3::new(64.0, 64.0, 128.0),
        "CONCRETE/CONCRETEWALL001A",
    )
    .unwrap();
    map.blocks.push(ground);
    map.blocks.push(pillar);
    let report = run_all_checks(&map);
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "unsealed_cave_displacement"),
        "small structural brush on open-sky terrain must NOT trigger unsealed_cave_displacement: {:#?}",
        report.findings
    );
}
