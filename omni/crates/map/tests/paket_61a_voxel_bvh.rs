//! Regression tests for Paket 6.1a: 3D watertight voxel leak radar, 3D areaportal seal engine,
//! `.phy` hull DTOs, and 3D AABB-BVH Empires spawn-stuck detection.

use glam::DVec3;
use omni_map::{
    Block, CheckContext, DisplacementGrid, Entity, Map, ModelHullBounds, PhyConvexHull,
    PhyModelHulls, check_areaportal_seal_3d, find_stuck_spawns_3d_bvh, format_cordon_vmf_block,
    run_3d_voxel_leak_radar, transform_phy_hull_world_edges,
};
use std::sync::Arc;

fn add_box(map: &mut Map, id: &str, min: [f64; 3], max: [f64; 3], mat: &str) {
    map.blocks.push(
        Block::from_aabb(id, DVec3::from_array(min), DVec3::from_array(max), mat)
            .expect("valid block"),
    );
}

fn make_box_phy(half_x: f32, half_y: f32, half_z: f32) -> PhyModelHulls {
    let vertices = vec![
        [-half_x, -half_y, -half_z],
        [half_x, -half_y, -half_z],
        [half_x, half_y, -half_z],
        [-half_x, half_y, -half_z],
        [-half_x, -half_y, half_z],
        [half_x, -half_y, half_z],
        [half_x, half_y, half_z],
        [-half_x, half_y, half_z],
    ];
    let triangles = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [1, 2, 6],
        [1, 6, 5],
        [3, 0, 4],
        [3, 4, 7],
    ];
    PhyModelHulls {
        hulls: vec![PhyConvexHull {
            vertices,
            triangles,
        }],
        surfaceprop: "concrete".to_owned(),
        concave: false,
    }
}

fn room_with_east_doorway(gap_y0: f64, gap_y1: f64, gap_z1: f64) -> Map {
    let mut map = Map::new();
    let (w, d, h, t) = (384.0, 256.0, 160.0, 16.0);
    let m = "DEV/DEV_MEASUREWALL01A";
    add_box(&mut map, "floor", [-t, -t, -t], [w + t, d + t, 0.0], m);
    add_box(&mut map, "ceil", [-t, -t, h], [w + t, d + t, h + t], m);
    add_box(&mut map, "west", [-t, 0.0, 0.0], [0.0, d, h], m);
    add_box(&mut map, "south", [-t, -t, 0.0], [w + t, 0.0, h], m);
    add_box(&mut map, "north", [-t, d, 0.0], [w + t, d + t, h], m);
    add_box(&mut map, "east_s", [w, 0.0, 0.0], [w + t, gap_y0, h], m);
    add_box(&mut map, "east_n", [w, gap_y1, 0.0], [w + t, d, h], m);
    if gap_z1 < h {
        add_box(
            &mut map,
            "east_top",
            [w, gap_y0, gap_z1],
            [w + t, gap_y1, h],
            m,
        );
    }
    map.entities
        .push(Entity::point("light_in", "light").with_property("origin", "192 128 96"));
    map
}

fn two_rooms_with_areaportal(side_gap: bool) -> (Map, Entity) {
    let mut map = Map::new();
    let (t, h, d) = (16.0, 160.0, 256.0);
    let m = "DEV/DEV_MEASUREWALL01A";
    // Outer shell spanning x in [0, 528], y in [0, 256], z in [0, 160].
    add_box(&mut map, "floor", [-t, -t, -t], [528.0 + t, d + t, 0.0], m);
    add_box(&mut map, "ceil", [-t, -t, h], [528.0 + t, d + t, h + t], m);
    add_box(&mut map, "west", [-t, 0.0, 0.0], [0.0, d, h], m);
    add_box(&mut map, "east", [528.0, 0.0, 0.0], [528.0 + t, d, h], m);
    add_box(&mut map, "south", [-t, -t, 0.0], [528.0 + t, 0.0, h], m);
    add_box(&mut map, "north", [-t, d, 0.0], [528.0 + t, d + t, h], m);
    // Dividing wall at x in [256, 272] with doorway y in [96, 160], z in [0, 128].
    add_box(&mut map, "div_s", [256.0, 0.0, 0.0], [272.0, 96.0, h], m);
    let north_y0 = if side_gap { 208.0 } else { 160.0 };
    add_box(&mut map, "div_n", [256.0, north_y0, 0.0], [272.0, d, h], m);
    add_box(
        &mut map,
        "div_top",
        [256.0, 96.0, 128.0],
        [272.0, north_y0, h],
        m,
    );
    let portal_blk = Block::from_aabb(
        "ap_blk",
        DVec3::new(256.0, 96.0, 0.0),
        DVec3::new(272.0, 160.0, 128.0),
        "TOOLS/TOOLSAREAPORTAL",
    )
    .expect("portal block");
    let portal = Entity::brush("ap_main", "func_areaportal", vec![portal_blk])
        .with_property("PortalVersion", "1")
        .with_property("StartOpen", "1");
    map.entities.push(portal.clone());
    (map, portal)
}

#[test]
fn leak_radar_sealed_vs_doorway_gap_vs_func_detail_and_thin_wall() {
    let sealed = Map::sealed_test_room().expect("sealed room");
    let res = run_3d_voxel_leak_radar(&sealed);
    assert!(
        !res.leaked,
        "sealed 16 HU room must not false-leak: {res:?}"
    );
    assert_eq!(res.sealing_solid_count, 6);
    assert_eq!(res.tested_entity_count, 1);
    assert!(res.leak_path_hu.is_empty());

    // 64x64 HU doorway gap must leak with a valid polyline from light_in to outer void.
    let doorway = room_with_east_doorway(96.0, 160.0, 64.0);
    let leak_res = run_3d_voxel_leak_radar(&doorway);
    assert!(leak_res.leaked, "64x64 doorway to void must leak");
    assert_eq!(leak_res.leaking_entity_id.as_deref(), Some("light_in"));
    assert_eq!(leak_res.leaking_classname.as_deref(), Some("light"));
    assert!(leak_res.leak_path_hu.len() >= 2);
    assert_eq!(leak_res.leak_path_hu[0], [192.0, 128.0, 96.0]);
    let exit = leak_res.leak_exit_hu.expect("exit coord");
    assert!(
        exit[0] > 384.0 || exit[0] < 0.0 || exit[1] > 256.0 || exit[1] < 0.0 || exit[2] > 160.0,
        "leak exit must lie outside the room: {exit:?}"
    );

    // Converting the east wall to func_detail must leak (brush entities never seal).
    let mut detail_map = Map::leaking_test_room().expect("leaking room");
    let detail_blk = Block::from_aabb(
        "east_detail",
        DVec3::new(384.0, 0.0, 0.0),
        DVec3::new(400.0, 256.0, 160.0),
        "DEV/DEV_MEASUREWALL01A",
    )
    .expect("detail wall");
    detail_map
        .entities
        .push(Entity::brush("fd_east", "func_detail", vec![detail_blk]));
    let detail_res = run_3d_voxel_leak_radar(&detail_map);
    assert!(
        detail_res.leaked,
        "func_detail wall must never seal against void"
    );

    // Non-sealing tool material (toolsplayerclip) must leak; prop_static outside must not seed.
    let mut clip_map = Map::leaking_test_room().expect("leaking room");
    add_box(
        &mut clip_map,
        "east_clip",
        [384.0, 0.0, 0.0],
        [400.0, 256.0, 160.0],
        "TOOLS/TOOLSPLAYERCLIP",
    );
    let clip_res = run_3d_voxel_leak_radar(&clip_map);
    assert!(
        clip_res.leaked,
        "toolsplayerclip wall must not seal against void"
    );

    let mut prop_only = Map::sealed_test_room().expect("sealed room");
    prop_only.entities.push(
        Entity::point("outside_prop", "prop_static")
            .with_property("origin", "4000 4000 4000")
            .with_property("model", "models/props/test.mdl"),
    );
    let prop_res = run_3d_voxel_leak_radar(&prop_only);
    assert!(
        !prop_res.leaked,
        "outside prop_static must be excluded from leak seeds"
    );
    assert_eq!(prop_res.tested_entity_count, 1);

    // Thin 16 HU sealed room inside a large world (forcing coarser cell > 16 HU) must not leak.
    let mut thin_large = Map::sealed_test_room().expect("sealed room");
    add_box(
        &mut thin_large,
        "far_pillar",
        [2800.0, 2800.0, 0.0],
        [2864.0, 2864.0, 512.0],
        "DEV/DEV_MEASUREWALL01A",
    );
    let thin_res = run_3d_voxel_leak_radar(&thin_large);
    assert!(
        thin_res.grid_cell_hu > 16.0,
        "expected adaptive cell > 16 HU"
    );
    assert!(
        !thin_res.leaked,
        "16 HU wall must not leak even when cell > 16 HU: {thin_res:?}"
    );
}

#[test]
fn leak_radar_water_wall_large_empires_gap_and_outside_seed_isolation() {
    // Water never seals against void in VBSP.
    let mut water_map = Map::leaking_test_room().expect("leaking room");
    add_box(
        &mut water_map,
        "east_water",
        [384.0, 0.0, 0.0],
        [400.0, 256.0, 160.0],
        "NATURE/WATER_CANALS03",
    );
    let water_res = run_3d_voxel_leak_radar(&water_map);
    assert!(water_res.leaked, "water brush must never seal against void");

    // Outside entity sorting first by id must not mask an interior wall-gap leak.
    let mut masked = room_with_east_doorway(96.0, 160.0, 64.0);
    masked
        .entities
        .push(Entity::point("aaa_outside", "light").with_property("origin", "9999 9999 9999"));
    let masked_res = run_3d_voxel_leak_radar(&masked);
    assert!(masked_res.leaked, "interior doorway leak must still report");
    assert_eq!(
        masked_res.leaking_entity_id.as_deref(),
        Some("light_in"),
        "outside entity must be skipped so interior leak is reported"
    );

    // Full 8192x8192x2048 HU Empires-sized box with a 64x64 HU east-wall hole must leak at <= 64 HU.
    let mut big = Map::new();
    let (w, d, h, t) = (8192.0, 8192.0, 2048.0, 16.0);
    let m = "DEV/DEV_MEASUREWALL01A";
    add_box(&mut big, "floor", [-t, -t, -t], [w + t, d + t, 0.0], m);
    add_box(&mut big, "ceil", [-t, -t, h], [w + t, d + t, h + t], m);
    add_box(&mut big, "west", [-t, 0.0, 0.0], [0.0, d, h], m);
    add_box(&mut big, "south", [-t, -t, 0.0], [w + t, 0.0, h], m);
    add_box(&mut big, "north", [-t, d, 0.0], [w + t, d + t, h], m);
    add_box(&mut big, "east_s", [w, 0.0, 0.0], [w + t, 4064.0, h], m);
    add_box(&mut big, "east_n", [w, 4128.0, 0.0], [w + t, d, h], m);
    add_box(
        &mut big,
        "east_top",
        [w, 4064.0, 64.0],
        [w + t, 4128.0, h],
        m,
    );
    big.entities
        .push(Entity::point("big_light", "light").with_property("origin", "4096 4096 1024"));
    let big_res = run_3d_voxel_leak_radar(&big);
    assert!(
        big_res.grid_cell_hu <= 64.0,
        "8192x8192x2048 map must keep cell <= 64 HU: {}",
        big_res.grid_cell_hu
    );
    assert!(
        big_res.leaked,
        "64x64 HU hole on 8192x8192x2048 map must leak: {big_res:?}"
    );
    assert_eq!(big_res.leaking_entity_id.as_deref(), Some("big_light"));
}

#[test]
fn leak_radar_cordon_and_sky_camera_compartment() {
    let mut leaking = Map::leaking_test_room().expect("leaking room");
    leaking.vmf_extra.cordon_raw = Some(format_cordon_vmf_block(
        true,
        [-64.0, -64.0, -64.0],
        [448.0, 320.0, 224.0],
    ));
    let cordon_res = run_3d_voxel_leak_radar(&leaking);
    assert!(
        !cordon_res.leaked,
        "active cordon must seal interior entities"
    );

    // Separate sealed 3D skybox room far away keeps crisp cell size on playable room.
    let mut sky_map = Map::sealed_test_room().expect("sealed room");
    let (ox, oy, oz) = (8000.0, 8000.0, 0.0);
    let m = "TOOLS/TOOLSSKYBOX";
    add_box(
        &mut sky_map,
        "sky_floor",
        [ox, oy, oz - 16.0],
        [ox + 256.0, oy + 256.0, oz],
        m,
    );
    add_box(
        &mut sky_map,
        "sky_ceil",
        [ox, oy, oz + 128.0],
        [ox + 256.0, oy + 256.0, oz + 144.0],
        m,
    );
    add_box(
        &mut sky_map,
        "sky_w",
        [ox - 16.0, oy, oz],
        [ox, oy + 256.0, oz + 128.0],
        m,
    );
    add_box(
        &mut sky_map,
        "sky_e",
        [ox + 256.0, oy, oz],
        [ox + 272.0, oy + 256.0, oz + 128.0],
        m,
    );
    add_box(
        &mut sky_map,
        "sky_s",
        [ox - 16.0, oy - 16.0, oz],
        [ox + 272.0, oy, oz + 128.0],
        m,
    );
    add_box(
        &mut sky_map,
        "sky_n",
        [ox - 16.0, oy + 256.0, oz],
        [ox + 272.0, oy + 272.0, oz + 128.0],
        m,
    );
    sky_map.entities.push(
        Entity::point("sky_cam", "sky_camera")
            .with_property("origin", "8128 8128 64")
            .with_property("scale", "16"),
    );
    let sky_res = run_3d_voxel_leak_radar(&sky_map);
    assert!(!sky_res.leaked, "isolated sealed sky_camera room must pass");
    assert_eq!(
        sky_res.grid_cell_hu, 16.0,
        "sky_camera room must isolate cleanly"
    );
}

#[test]
fn areaportal_3d_sealed_vs_side_gap() {
    let (sealed_map, sealed_portal) = two_rooms_with_areaportal(false);
    let sealed_leak = check_areaportal_seal_3d(&sealed_map, &sealed_portal);
    assert!(
        sealed_leak.is_none(),
        "sealed areaportal must return None: {sealed_leak:?}"
    );

    let (gap_map, gap_portal) = two_rooms_with_areaportal(true);
    let bypass = check_areaportal_seal_3d(&gap_map, &gap_portal)
        .expect("areaportal with 48 HU side gap must report bypass path");
    assert!(
        bypass.len() >= 3,
        "bypass must detour around portal: {bypass:?}"
    );
    let first = bypass.first().expect("first point");
    let last = bypass.last().expect("last point");
    assert!(
        (first[0] - last[0]).abs() > 16.0,
        "bypass must connect +n and -n sides"
    );
}

#[test]
fn spawn_stuck_3d_bvh_handles_floor_wall_displacement_and_rotated_phy() {
    let mut map = Map::new();
    // Solid floor at z in [-16, 0], wall at x in [200, 232], water brush, and toolsclip brush.
    add_box(
        &mut map,
        "floor",
        [-256.0, -256.0, -16.0],
        [512.0, 512.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    );
    add_box(
        &mut map,
        "wall_east",
        [200.0, -128.0, 0.0],
        [232.0, 128.0, 128.0],
        "DEV/DEV_MEASUREWALL01A",
    );
    add_box(
        &mut map,
        "water_pool",
        [-220.0, 180.0, -16.0],
        [-100.0, 300.0, 64.0],
        "NATURE/WATER_CANALS03",
    );
    add_box(
        &mut map,
        "clip_block",
        [-200.0, -200.0, 0.0],
        [-160.0, -160.0, 96.0],
        "TOOLS/TOOLSPLAYERCLIP",
    );

    // Displacement slab with a raised hill centered at (0, 256) peaking at z = 64.
    let mut disp_blk = Block::from_aabb(
        "disp_hill",
        DVec3::new(-128.0, 128.0, -16.0),
        DVec3::new(128.0, 384.0, 0.0),
        "NATURE/BLENDGRASSDIRT",
    )
    .expect("disp block");
    let top_face = disp_blk
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .expect("top face");
    let mut grid = DisplacementGrid::flat(2, [-128.0, 128.0, 0.0]).expect("flat grid");
    for r in 0..5 {
        for c in 0..5 {
            let i = grid.idx(r, c);
            if (1..=3).contains(&r) && (1..=3).contains(&c) {
                grid.distances[i] = 64.0;
            }
        }
    }
    top_face.displacement = Some(Arc::new(grid));
    map.blocks.push(disp_blk);

    // Spawns:
    // 1. Clean grounded spawn inside open space (and another inside non-solid water).
    map.entities
        .push(Entity::point("sp_clean", "emp_info_player_imp").with_property("origin", "0 0 0"));
    map.entities.push(
        Entity::point("sp_water", "emp_info_player_nf").with_property("origin", "-160 240 0"),
    );
    // 2. Embedded in solid wall.
    map.entities
        .push(Entity::point("sp_wall", "emp_info_player_imp").with_property("origin", "192 0 0"));
    // 3. Sunk below floor.
    map.entities
        .push(Entity::point("sp_sunk", "info_player_start").with_property("origin", "64 0 -10"));
    // 4. Clipped into displacement hill.
    map.entities
        .push(Entity::point("sp_disp", "emp_info_player_nf").with_property("origin", "0 256 16"));
    // 5. Clipped into toolsplayerclip (player-solid!).
    map.entities.push(
        Entity::point("sp_clip", "emp_info_player_imp").with_property("origin", "-180 -180 0"),
    );

    // 6. Rotated .phy prop (long thin bar along local X, rotated yaw = 90 deg -> aligns along Y!).
    let bar_phy = make_box_phy(64.0, 10.0, 32.0);
    let edges = transform_phy_hull_world_edges(
        &bar_phy,
        DVec3::new(360.0, 0.0, 32.0),
        DVec3::new(0.0, 90.0, 0.0),
    );
    assert_eq!(
        edges.len(),
        18,
        "box with 12 triangles must deduplicate to 18 unique wireframe edges"
    );

    map.entities.push(
        Entity::point("prop_bar", "prop_static")
            .with_property("origin", "360 0 32")
            .with_property("angles", "0 90 0")
            .with_property("model", "models/props/bar.mdl"),
    );
    // Spawn on +X side misses rotated bar (because bar now extends along Y!), spawn on +Y hits it!
    map.entities.push(
        Entity::point("sp_phy_miss", "emp_info_player_imp").with_property("origin", "416 0 0"),
    );
    map.entities.push(
        Entity::point("sp_phy_hit", "emp_info_player_imp").with_property("origin", "360 48 0"),
    );

    // Fallback model_bounds OBB prop.
    map.entities.push(
        Entity::point("prop_aabb", "prop_static")
            .with_property("origin", "360 -200 32")
            .with_property("model", "models/props/crate.mdl"),
    );
    map.entities.push(
        Entity::point("sp_aabb_hit", "emp_info_player_nf").with_property("origin", "360 -200 0"),
    );

    let mut ctx = CheckContext::default();
    ctx.model_phy_hulls
        .insert("models/props/bar.mdl".to_owned(), bar_phy);
    ctx.model_bounds.insert(
        "models/props/crate.mdl".to_owned(),
        ModelHullBounds {
            min: DVec3::new(-24.0, -24.0, -32.0),
            max: DVec3::new(24.0, 24.0, 32.0),
            static_prop_ok: true,
        },
    );

    // Confirm CheckContext serde roundtrip preserves model_phy_hulls.
    let json = serde_json::to_string(&ctx).expect("serialize CheckContext");
    let ctx_rt: CheckContext = serde_json::from_str(&json).expect("deserialize CheckContext");
    assert_eq!(ctx_rt.model_phy_hulls.len(), 1);

    let hits = find_stuck_spawns_3d_bvh(&map, &ctx_rt);
    let pairs: Vec<(&str, &str, &str)> = hits
        .iter()
        .map(|h| {
            (
                h.entity_id.as_str(),
                h.blocker_id.as_str(),
                h.blocker_kind.as_str(),
            )
        })
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("sp_aabb_hit", "prop_aabb", "prop_aabb"),
            ("sp_clip", "clip_block", "world_brush"),
            ("sp_disp", "disp_hill", "displacement"),
            ("sp_phy_hit", "prop_bar", "prop_phy"),
            ("sp_sunk", "floor", "world_brush"),
            ("sp_wall", "wall_east", "world_brush"),
        ],
        "unexpected spawn stuck hits: {pairs:?}"
    );
}
