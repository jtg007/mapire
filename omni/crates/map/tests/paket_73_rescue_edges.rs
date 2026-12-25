use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    Block, BspRescueOptions, DisplacementGrid, Entity, Map, RebaseTargetMode, analyze_bsp_rescue,
    apply_bsp_rescue_to_map, apply_bsp_rescue_with_spawn_origins, apply_smart_rebase_to_map,
    preview_smart_rebase_readonly,
};

fn box_blk(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn pt(id: &str, cls: &str, kvs: &[(&str, &str)]) -> Entity {
    let mut e = Entity::point(id, cls);
    for &(k, v) in kvs {
        e.properties.insert(k.to_owned(), v.to_owned());
    }
    e
}

fn sealed_box_map(lo: [f64; 3], hi: [f64; 3], thickness: f64) -> Map {
    let mut map = Map::new();
    let t = thickness;
    let wall = "DEV/DEV_MEASUREWALL01A";
    let floor = "DEV/DEV_MEASUREGENERIC01B";
    map.blocks.push(box_blk(
        "floor",
        [lo[0] - t, lo[1] - t, lo[2] - t],
        [hi[0] + t, hi[1] + t, lo[2]],
        floor,
    ));
    map.blocks.push(box_blk(
        "ceiling",
        [lo[0] - t, lo[1] - t, hi[2]],
        [hi[0] + t, hi[1] + t, hi[2] + t],
        floor,
    ));
    map.blocks.push(box_blk(
        "west",
        [lo[0] - t, lo[1], lo[2]],
        [lo[0], hi[1], hi[2]],
        wall,
    ));
    map.blocks.push(box_blk(
        "east",
        [hi[0], lo[1], lo[2]],
        [hi[0] + t, hi[1], hi[2]],
        wall,
    ));
    map.blocks.push(box_blk(
        "south",
        [lo[0] - t, lo[1] - t, lo[2]],
        [hi[0] + t, lo[1], hi[2]],
        wall,
    ));
    map.blocks.push(box_blk(
        "north",
        [lo[0] - t, hi[1], lo[2]],
        [hi[0] + t, hi[1] + t, hi[2]],
        wall,
    ));
    map
}

#[test]
fn indoor_bunker_spawn_lifts_inside_room_never_onto_roof() {
    let mut map = sealed_box_map([0.0, 0.0, 0.0], [384.0, 256.0, 128.0], 16.0);
    map.entities.push(pt(
        "spawn_bunker",
        "emp_info_player_imp",
        &[("origin", "192 128 -8")],
    ));
    let phy = BTreeMap::new();
    let report = analyze_bsp_rescue(&map, &phy);
    assert_eq!(report.stuck_spawn_ids, vec!["spawn_bunker"]);

    let res = apply_bsp_rescue_to_map(&mut map, &phy, &BspRescueOptions::default());
    assert_eq!(res.spawns_unstuck, 1);
    let z = map
        .entities
        .iter()
        .find(|e| e.id == "spawn_bunker")
        .unwrap()
        .origin()
        .unwrap()
        .z;
    assert!(
        z > 0.0 && z < 128.0 - 72.0,
        "expected inside room, got z={z}"
    );
    assert_eq!(z, 8.0);
    assert!(analyze_bsp_rescue(&map, &phy).findings.is_empty());
}

#[test]
fn tight_32hu_box_spawn_is_not_falsely_fixed_or_teleported_to_roof() {
    let mut map = sealed_box_map([0.0, 0.0, 0.0], [128.0, 128.0, 32.0], 16.0);
    map.entities.push(pt(
        "spawn_tight",
        "emp_info_player_nf",
        &[("origin", "64 64 4")],
    ));
    let phy = BTreeMap::new();
    let opts = BspRescueOptions {
        fix_fog_farz: false,
        ..BspRescueOptions::default()
    };
    let report = analyze_bsp_rescue(&map, &phy);
    assert_eq!(report.stuck_spawn_ids, vec!["spawn_tight"]);

    let res = apply_bsp_rescue_to_map(&mut map, &phy, &opts);
    assert_eq!(res.spawns_unstuck, 0);
    assert!(!res.applied);
    let origin = map
        .entities
        .iter()
        .find(|e| e.id == "spawn_tight")
        .unwrap()
        .origin()
        .unwrap();
    assert_eq!(origin, DVec3::new(64.0, 64.0, 4.0));
}

#[test]
fn sky_camera_fogmaxdensity_mismatch_is_detected_and_fixed_with_ascii_dash() {
    let mut map = Map::sealed_test_room().unwrap();
    map.entities.push(pt(
        "fog",
        "env_fog_controller",
        &[
            ("fogenable", "1"),
            ("spawnflags", "1"),
            ("farz", "49152"),
            ("fogstart", "4096"),
            ("fogend", "24576"),
            ("fogcolor", "185 204 226"),
            ("fogmaxdensity", "0.65"),
        ],
    ));
    map.entities.push(pt(
        "cam",
        "sky_camera",
        &[
            ("scale", "16"),
            ("fogenable", "1"),
            ("fogstart", "256"),
            ("fogend", "1536"),
            ("fogcolor", "185 204 226"),
            ("fogmaxdensity", "0.20"),
        ],
    ));
    let phy = BTreeMap::new();
    let report = analyze_bsp_rescue(&map, &phy);
    assert!(report.needs_sky_camera_sync);
    let f = report
        .findings
        .iter()
        .find(|f| f.code == "sky_camera_fog_mismatch")
        .unwrap();
    assert!(f.detail_en.contains("fogmaxdensity"));
    assert!(!f.detail_de.contains('\u{2014}') && !f.detail_en.contains('\u{2014}'));

    let res = apply_bsp_rescue_to_map(&mut map, &phy, &BspRescueOptions::default());
    assert!(res.sky_camera_fog_synced);
    assert_eq!(
        map.entities
            .iter()
            .find(|e| e.id == "cam")
            .unwrap()
            .properties["fogmaxdensity"],
        "0.65"
    );
    assert!(analyze_bsp_rescue(&map, &phy).findings.is_empty());
}

#[test]
fn compute_safe_farz_includes_brush_entities_and_displacement_extents() {
    let mut map = Map::sealed_test_room().unwrap();
    let far_ent_blk = box_blk(
        "far_detail",
        [30_000.0, 0.0, 0.0],
        [30_128.0, 128.0, 128.0],
        "DEV/DEV_MEASUREWALL01A",
    );
    map.entities
        .push(Entity::brush("far_ent", "func_detail", vec![far_ent_blk]));

    let mut disp_slab = box_blk(
        "tall_disp",
        [0.0, 0.0, -32.0],
        [256.0, 256.0, 0.0],
        "nature/blendgrassdirt",
    );
    let top = disp_slab
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let mut heights = vec![0.0; 25];
    heights[12] = 40_000.0;
    let grid =
        DisplacementGrid::from_height_grid(2, [0.0, 0.0, 0.0], 0.0, &heights, &[0.0; 25]).unwrap();
    disp_slab.faces[top].displacement = Some(Arc::new(grid));
    map.blocks.push(disp_slab);

    let phy = BTreeMap::new();
    let report = analyze_bsp_rescue(&map, &phy);
    // Diagonal spans at least sqrt(30128^2 + 40000^2) ~= 50074 HU, + 8192 > 58000 HU.
    assert!(
        report.recommended_farz_hu > 58_000,
        "expected farz > 58000, got {}",
        report.recommended_farz_hu
    );
}

#[test]
fn thin_structural_wall_is_preserved_while_micro_sliver_is_pruned() {
    let mut map = Map::sealed_test_room().unwrap();
    map.blocks.push(box_blk(
        "thin_glass_wall",
        [100.0, 100.0, 0.0],
        [100.5, 356.0, 256.0],
        "DEV/DEV_MEASUREWALL01A",
    ));
    map.blocks.push(box_blk(
        "micro_sliver",
        [200.0, 200.0, 0.0],
        [200.5, 200.5, 0.5],
        "DEV/DEV_MEASUREWALL01A",
    ));
    let phy = BTreeMap::new();
    let report = analyze_bsp_rescue(&map, &phy);
    assert_eq!(report.micro_brush_ids, vec!["micro_sliver"]);

    let res = apply_bsp_rescue_to_map(&mut map, &phy, &BspRescueOptions::default());
    assert_eq!(res.micro_brushes_pruned, 1);
    assert!(map.blocks.iter().any(|b| b.id == "thin_glass_wall"));
    assert!(map.blocks.iter().all(|b| b.id != "micro_sliver"));
    assert!(analyze_bsp_rescue(&map, &phy).findings.is_empty());
}

#[test]
fn preview_smart_rebase_readonly_matches_apply_exactly() {
    let mut map = Map::sealed_test_room().unwrap();
    let mut disp_slab = box_blk(
        "disp",
        [0.0, 0.0, -32.0],
        [256.0, 256.0, 0.0],
        "nature/blend",
    );
    let top = disp_slab
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let grid = DisplacementGrid::from_height_grid(2, [0.0, 0.0, 0.0], 0.0, &[8.0; 25], &[0.0; 25])
        .unwrap();
    disp_slab.faces[top].displacement = Some(Arc::new(grid));
    map.blocks.push(disp_slab);
    map.entities.push(Entity::brush(
        "d",
        "func_detail",
        vec![box_blk("db", [8.0, 8.0, 0.0], [40.0, 40.0, 32.0], "wall")],
    ));
    map.entities.push(pt(
        "ov",
        "info_overlay",
        &[("origin", "16 16 8"), ("BasisOrigin", "16 16 8")],
    ));
    map.vmf_extra.cordon_raw = Some(
        "cordon\n{\n\t\"mins\" \"(0 0 0)\"\n\t\"maxs\" \"(512 512 256)\"\n\t\"active\" \"1\"\n}\n"
            .to_owned(),
    );
    map.vmf_extra.cameras_raw =
        Some("cameras\n{\n\tcamera\n\t{\n\t\t\"position\" \"[64 64 64]\"\n\t\t\"look\" \"[0 0 0]\"\n\t}\n}\n".to_owned());

    let mode = RebaseTargetMode::CenterToOrigin {
        snap_grid_hu: 16.0,
        keep_z: true,
    };
    let preview = preview_smart_rebase_readonly(&map, mode).unwrap();
    let mut cloned = map.clone();
    let applied = apply_smart_rebase_to_map(&mut cloned, preview.delta_hu).unwrap();
    assert_eq!(preview, applied);

    let zero_prev = preview_smart_rebase_readonly(&map, RebaseTargetMode::Delta([0.0; 3])).unwrap();
    let mut zclone = map.clone();
    let zero_app = apply_smart_rebase_to_map(&mut zclone, [0.0; 3]).unwrap();
    assert_eq!(zero_prev, zero_app);
}

#[test]
fn apply_bsp_rescue_with_precomputed_spawn_origins_applies_exact_map_origins() {
    let mut map = sealed_box_map([0.0, 0.0, 0.0], [384.0, 256.0, 128.0], 16.0);
    map.entities.push(pt(
        "spawn_a",
        "emp_info_player_imp",
        &[("origin", "192 128 -8")],
    ));
    map.entities.push(pt(
        "spawn_b",
        "emp_info_player_nf",
        &[("origin", "64 64 8")],
    ));
    let mut pre = BTreeMap::new();
    pre.insert("spawn_a".to_owned(), "192 128 8".to_owned());
    pre.insert("spawn_b".to_owned(), "64 64 8".to_owned()); // unchanged
    let phy = BTreeMap::new();
    let res = apply_bsp_rescue_with_spawn_origins(
        &mut map,
        &phy,
        &BspRescueOptions::default(),
        Some(&pre),
    );
    assert_eq!(res.spawns_unstuck, 1);
    assert_eq!(
        map.entities
            .iter()
            .find(|e| e.id == "spawn_a")
            .unwrap()
            .properties["origin"],
        "192 128 8"
    );
    assert!(analyze_bsp_rescue(&map, &phy).findings.is_empty());
}

#[test]
fn spawn_below_floor_slab_lifts_onto_interior_floor_below_ceiling() {
    let mut map = sealed_box_map([0.0, 0.0, 0.0], [384.0, 256.0, 256.0], 32.0);
    map.entities.push(pt(
        "spawn_void",
        "emp_info_player_imp",
        &[("origin", "192 128 -40")],
    ));
    let phy = BTreeMap::new();
    let report = analyze_bsp_rescue(&map, &phy);
    assert_eq!(report.stuck_spawn_ids, vec!["spawn_void"]);

    let res = apply_bsp_rescue_to_map(&mut map, &phy, &BspRescueOptions::default());
    assert_eq!(res.spawns_unstuck, 1);
    let z = map
        .entities
        .iter()
        .find(|e| e.id == "spawn_void")
        .unwrap()
        .origin()
        .unwrap()
        .z;
    assert_eq!(z, 8.0);
    assert!(z < 256.0);
    assert!(analyze_bsp_rescue(&map, &phy).findings.is_empty());
}
