//! Integration tests for Phase 8, Paket 8.1 (`omni-map` 3D spatial raycast & surface sampler).

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{
    Block, Entity, Map, PhyConvexHull, PhyModelHulls, SpatialHitKind, create_displacement_on_block,
    raycast_map, sample_map_surface,
};

fn aabb(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn water_box(id: &str, lo: [f64; 3], hi: [f64; 3]) -> Block {
    let mut b = aabb(id, lo, hi, "TOOLS/TOOLSNODRAW");
    let top = b.faces.iter_mut().find(|f| f.plane.normal.z > 0.9);
    top.unwrap().material = "NATURE/WATER_CANALS03".to_owned();
    b
}

fn box_phy(hx: f32, hy: f32, z0: f32, z1: f32) -> PhyModelHulls {
    let v = vec![
        [-hx, -hy, z0],
        [hx, -hy, z0],
        [hx, hy, z0],
        [-hx, hy, z0],
        [-hx, -hy, z1],
        [hx, -hy, z1],
        [hx, hy, z1],
        [-hx, hy, z1],
    ];
    let t = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    PhyModelHulls {
        hulls: vec![PhyConvexHull {
            vertices: v,
            triangles: t,
        }],
        surfaceprop: "solidmetal".to_owned(),
        concave: false,
    }
}

fn power3_hill_block(id: &str, peak: f64) -> Block {
    let mut blk = aabb(
        id,
        [-256.0, -256.0, -32.0],
        [256.0, 256.0, 0.0],
        "NATURE/GRASS01",
    );
    create_displacement_on_block(&mut blk, &[], 3).unwrap();
    let rec = blk.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|r| r.normal_out.z > 0.9).unwrap();
    let ti = rf.face_index;
    let disp = std::sync::Arc::make_mut(blk.faces[ti].displacement.as_mut().unwrap());
    let (side, (bp, _)) = (
        disp.side(),
        disp.eval_world_positions(&rf.vertices, rf.normal_out)
            .unwrap(),
    );
    for r in 0..side {
        for c in 0..side {
            let p = bp[r * side + c];
            let z = peak
                * (1.0 - (p.x / 256.0).abs()).clamp(0.0, 1.0)
                * (1.0 - (p.y / 256.0).abs()).clamp(0.0, 1.0);
            disp.set_vertex_world_pos(r, c, p, rf.normal_out, DVec3::new(p.x, p.y, z));
        }
    }
    blk
}

fn near(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() < eps
}

#[test]
fn raycast_hits_wall_and_respects_include_tools() {
    let mut map = Map::new();
    map.blocks.extend([
        aabb(
            "floor",
            [-256.0, -256.0, -32.0],
            [256.0, 256.0, 0.0],
            "DEV/CONCRETE",
        ),
        aabb(
            "wall",
            [100.0, -128.0, 0.0],
            [132.0, 128.0, 160.0],
            "DEV/WALL",
        ),
        aabb(
            "sky",
            [-256.0, -256.0, 256.0],
            [256.0, 256.0, 288.0],
            "TOOLS/TOOLSSKYBOX",
        ),
        aabb(
            "clip",
            [40.0, -32.0, 0.0],
            [56.0, 32.0, 128.0],
            "TOOLS/TOOLSCLIP",
        ),
        aabb(
            "nd",
            [-160.0, -64.0, 0.0],
            [-128.0, 64.0, 96.0],
            "TOOLS/TOOLSNODRAW",
        ),
    ]);
    let empty = BTreeMap::new();
    let cast = |o, d, t, tools| raycast_map(&map, &empty, o, d, t, tools).unwrap();

    let w = cast([0.0, 0.0, 64.0], [2.0, 0.0, 0.0], 500.0, false).expect("hit wall");
    assert_eq!((w.kind, w.id.as_str()), (SpatialHitKind::Block, "wall"));
    assert_eq!(w.material.as_deref(), Some("DEV/WALL"));
    assert!(w.face_index.is_some() && !w.walkable && !w.vehicle_passable);
    assert!(near(w.position[0], 100.0, 1e-6) && near(w.distance_hu, 100.0, 1e-6));
    assert!(near(w.normal[0], -1.0, 1e-6) && near(w.slope_deg, 90.0, 1e-6));

    assert_eq!(
        cast([0.0, 0.0, 64.0], [1.0, 0.0, 0.0], 500.0, true)
            .unwrap()
            .id,
        "clip"
    );

    let fl = cast([0.0, 0.0, 400.0], [0.0, 0.0, -1.0], 600.0, false).expect("pass sky");
    assert_eq!(fl.id, "floor");
    assert!(near(fl.position[2], 0.0, 1e-6) && near(fl.slope_deg, 0.0, 1e-6));
    assert!(fl.walkable && fl.vehicle_passable);

    let sk = cast([0.0, 0.0, 400.0], [0.0, 0.0, -1.0], 600.0, true).expect("hit sky");
    assert_eq!(
        (sk.id.as_str(), sk.material.as_deref()),
        ("sky", Some("TOOLS/TOOLSSKYBOX"))
    );
    assert!(near(sk.position[2], 288.0, 1e-6));

    assert_eq!(
        cast([0.0, 0.0, 48.0], [-1.0, 0.0, 0.0], 400.0, false)
            .unwrap()
            .id,
        "nd"
    );
}

#[test]
fn raycast_and_surface_hit_power3_displacement_hill_and_cliff() {
    let empty = BTreeMap::new();
    let mut map = Map::new();
    map.blocks.push(power3_hill_block("disp_hill", 48.0));

    let peak = sample_map_surface(&map, &empty, 0.0, 0.0, None).unwrap();
    assert_eq!(peak.hit_kind, Some(SpatialHitKind::Displacement));
    assert_eq!(peak.hit_id.as_deref(), Some("disp_hill"));
    assert!(near(peak.ground_z.unwrap(), 48.0, 1e-4) && peak.walkable);

    let fl = raycast_map(
        &map,
        &empty,
        [128.0, 0.0, 200.0],
        [0.0, 0.0, -1.0],
        400.0,
        false,
    )
    .unwrap()
    .expect("flank hit");
    assert_eq!(fl.kind, SpatialHitKind::Displacement);
    assert!(near(fl.position[2], 24.0, 1e-3));
    assert!(fl.slope_deg > 5.0 && fl.slope_deg < 28.0 && fl.walkable && fl.vehicle_passable);

    let mut cliff_map = Map::new();
    cliff_map
        .blocks
        .push(power3_hill_block("disp_cliff", 320.0));
    let cl = sample_map_surface(&cliff_map, &empty, 128.0, 0.0, None).unwrap();
    assert_eq!(cl.hit_kind, Some(SpatialHitKind::Displacement));
    assert!(near(cl.ground_z.unwrap(), 160.0, 1e-3) && cl.slope_deg.unwrap() > 45.0);
    assert!(!cl.walkable && !cl.vehicle_passable);
}

#[test]
fn raycast_hits_entity_brush_and_prop_phy_hull() {
    let mut map = Map::new();
    map.blocks.push(aabb(
        "floor",
        [-512.0, -512.0, -32.0],
        [512.0, 512.0, 0.0],
        "DEV/CONCRETE",
    ));
    let door = aabb(
        "door_b",
        [80.0, -64.0, 0.0],
        [96.0, 64.0, 128.0],
        "DEV/METAL",
    );
    map.entities
        .push(Entity::brush("door_1", "func_door", vec![door]));
    let mut phy = BTreeMap::new();
    phy.insert(
        "models/props/crate.mdl".to_owned(),
        box_phy(24.0, 24.0, 0.0, 48.0),
    );
    map.entities.extend([
        Entity::point("crate_1", "prop_static")
            .with_property("model", "models\\props\\crate.mdl")
            .with_property("origin", "-120 0 0"),
        Entity::point("dyn_1", "prop_dynamic")
            .with_property("model", "models/props/crate.mdl")
            .with_property("origin", "0 140 0")
            .with_property("angles", "0 90 0"),
    ]);
    let cast = |o, d| {
        raycast_map(&map, &phy, o, d, 300.0, false)
            .unwrap()
            .unwrap()
    };

    let dh = cast([0.0, 0.0, 64.0], [1.0, 0.0, 0.0]);
    assert_eq!(
        (dh.kind, dh.id.as_str()),
        (SpatialHitKind::EntityBrush, "door_1")
    );
    assert_eq!(dh.classname.as_deref(), Some("func_door"));
    assert!(near(dh.position[0], 80.0, 1e-6));

    let ph = cast([0.0, 0.0, 24.0], [-1.0, 0.0, 0.0]);
    assert_eq!(
        (ph.kind, ph.id.as_str()),
        (SpatialHitKind::PropHull, "crate_1")
    );
    assert_eq!(ph.classname.as_deref(), Some("prop_static"));
    assert!(near(ph.position[0], -96.0, 1e-5) && near(ph.normal[0], 1.0, 1e-5));

    let dyn_h = cast([0.0, 0.0, 24.0], [0.0, 1.0, 0.0]);
    assert_eq!(
        (dyn_h.kind, dyn_h.id.as_str()),
        (SpatialHitKind::PropHull, "dyn_1")
    );
    assert_eq!(dyn_h.classname.as_deref(), Some("prop_dynamic"));
    assert!(near(dyn_h.position[1], 116.0, 1e-5));
}

#[test]
fn surface_sampler_reports_water_ford_classes_and_tunnel_clearance() {
    let mut map = Map::new();
    map.blocks.extend([
        aabb(
            "floor_sh",
            [0.0, 0.0, -32.0],
            [256.0, 256.0, 0.0],
            "DEV/SAND",
        ),
        water_box("water_sh", [0.0, 0.0, 0.0], [256.0, 256.0, 32.0]),
        aabb(
            "bridge",
            [0.0, 0.0, 128.0],
            [64.0, 256.0, 144.0],
            "DEV/CONCRETE",
        ),
        aabb(
            "floor_dr",
            [512.0, 0.0, -96.0],
            [768.0, 256.0, -64.0],
            "DEV/MUD",
        ),
        aabb(
            "floor_ca",
            [1024.0, 0.0, -32.0],
            [1280.0, 256.0, 0.0],
            "DEV/MUD",
        ),
        water_box("water_ca", [1024.0, 0.0, 0.0], [1280.0, 256.0, 56.0]),
        aabb(
            "tun_f",
            [-512.0, 0.0, -32.0],
            [-256.0, 256.0, 0.0],
            "DEV/CONCRETE",
        ),
        aabb(
            "tun_r",
            [-512.0, 0.0, 180.0],
            [-256.0, 256.0, 212.0],
            "DEV/CONCRETE",
        ),
    ]);
    let deep = water_box("water_deep", [512.0, 0.0, -64.0], [768.0, 256.0, 32.0]);
    map.entities
        .push(Entity::brush("fw1", "func_water_analog", vec![deep]));
    let empty = BTreeMap::new();
    let sample = |x, y, z| sample_map_surface(&map, &empty, x, y, z).unwrap();

    let sh = sample(128.0, 128.0, None);
    assert!(near(sh.ground_z.unwrap(), 0.0, 1e-6) && near(sh.water_z.unwrap(), 32.0, 1e-6));
    assert!(near(sh.water_depth_hu.unwrap(), 32.0, 1e-6) && sh.ceiling_z.is_none());
    assert_eq!(sh.ford_class.as_deref(), Some("shallow_ford"));

    let br = sample(32.0, 128.0, None);
    assert!(near(br.ground_z.unwrap(), 144.0, 1e-6) && br.water_z.is_none());

    let ca = sample(1152.0, 128.0, None);
    assert!(near(ca.water_depth_hu.unwrap(), 56.0, 1e-6));
    assert_eq!(ca.ford_class.as_deref(), Some("caution"));

    let dr = sample(640.0, 128.0, None);
    assert!(
        near(dr.ground_z.unwrap(), -64.0, 1e-6) && near(dr.water_depth_hu.unwrap(), 96.0, 1e-6)
    );
    assert_eq!(dr.ford_class.as_deref(), Some("drown"));

    let tn = sample(-384.0, 128.0, Some(96.0));
    assert!(near(tn.ground_z.unwrap(), 0.0, 1e-6) && near(tn.ceiling_z.unwrap(), 180.0, 1e-6));
    assert!(near(tn.clearance_hu.unwrap(), 180.0, 1e-6) && tn.clearance_hu.unwrap() < 216.0);
    assert!(tn.water_z.is_none());
}

#[test]
fn invalid_inputs_return_errors_and_serde_uses_snake_case() {
    let (map, empty) = (Map::new(), BTreeMap::new());
    let bad = |o, d, t| raycast_map(&map, &empty, o, d, t, false).is_err();
    assert!(bad([0.0; 3], [0.0; 3], 100.0) && bad([f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0));
    assert!(bad([0.0; 3], [f64::INFINITY, 0.0, 0.0], 100.0) && bad([0.0; 3], [1.0, 0.0, 0.0], 0.0));
    assert!(bad([0.0; 3], [1.0, 0.0, 0.0], -10.0));
    assert!(sample_map_surface(&map, &empty, f64::NAN, 0.0, None).is_err());
    assert!(sample_map_surface(&map, &empty, 0.0, 0.0, Some(f64::INFINITY)).is_err());
    assert_eq!(
        serde_json::to_string(&SpatialHitKind::EntityBrush).unwrap(),
        "\"entity_brush\""
    );
    let es = sample_map_surface(&map, &empty, 0.0, 0.0, None).unwrap();
    assert!(es.ground_z.is_none() && !es.walkable);
}

#[test]
fn audit_fixes_disp_underside_floating_water_and_mixed_clip_face() {
    let empty = BTreeMap::new();

    // [M1] Upward ray from below terrain hits upward displacement with outward normal.
    let mut disp_map = Map::new();
    disp_map.blocks.push(power3_hill_block("disp_up", 48.0));
    let hit = raycast_map(
        &disp_map,
        &empty,
        [0.0, 0.0, -100.0],
        [0.0, 0.0, 1.0],
        300.0,
        false,
    )
    .unwrap()
    .expect("upward ray should hit displacement from below");
    assert_eq!(hit.kind, SpatialHitKind::Displacement);
    assert!(near(hit.position[2], 48.0, 1e-4) && hit.normal[2] > 0.0);

    // [M2] Floating water brush above dry floor does not mark floor submerged.
    let mut water_map = Map::new();
    water_map.blocks.extend([
        aabb(
            "dry_floor",
            [-128.0, -128.0, -32.0],
            [128.0, 128.0, 0.0],
            "DEV/CONCRETE",
        ),
        water_box("floating_water", [-64.0, -64.0, 100.0], [64.0, 64.0, 132.0]),
        aabb(
            "high_ceil",
            [-128.0, -128.0, 200.0],
            [128.0, 128.0, 232.0],
            "DEV/CONCRETE",
        ),
    ]);
    let dry = sample_map_surface(&water_map, &empty, 0.0, 0.0, Some(64.0)).unwrap();
    assert!(near(dry.ground_z.unwrap(), 0.0, 1e-6));
    assert!(dry.water_z.is_none() && dry.water_depth_hu.is_none() && dry.ford_class.is_none());

    // [M3] Solid brush with 1 accidental toolsclip face + 5 concrete faces remains solid.
    let mut mixed = aabb(
        "mixed_wall",
        [64.0, -64.0, 0.0],
        [96.0, 64.0, 128.0],
        "DEV/CONCRETE",
    );
    mixed
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.x < -0.9)
        .unwrap()
        .material = "TOOLS/TOOLSCLIP".to_owned();
    let mut mixed_map = Map::new();
    mixed_map.blocks.push(mixed);
    let mh = raycast_map(
        &mixed_map,
        &empty,
        [0.0, 0.0, 64.0],
        [1.0, 0.0, 0.0],
        200.0,
        false,
    )
    .unwrap()
    .expect("mixed concrete/clip brush should still be hit");
    assert_eq!(
        (mh.kind, mh.id.as_str()),
        (SpatialHitKind::Block, "mixed_wall")
    );
    assert!(near(mh.position[0], 64.0, 1e-6));
}
