use std::collections::BTreeSet;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    BiomeDressingKind, Block, BuildBlockReason, CheckContext, ClearanceVehicleProfile,
    EMPIRES_BUILD_TRACE_MASK, EMPIRES_ENTITY_TEMPLATES, EmpBuildingKind as K, EmpFaction as F,
    EmpiresCamoSkin as Skin, EmpiresTemplateCategory as Cat, Entity, GaugeClearanceStatus as St,
    Map, ModelHullBounds, Plane, camo_skin_for_biome, compute_commander_build_heatmap,
    compute_vehicle_slope_heatmap, create_displacement_on_block, emp_building_spec,
    evaluate_build_site_0x4600402b as eval0, evaluate_clearance_at as eval_clr,
    find_empires_template, find_unrestricted_buildable_roofs,
};

fn bx(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn cr(id: &str, lo: [f64; 3], hi: [f64; 3]) -> Entity {
    Entity::brush(
        id,
        "emp_comm_restrict",
        vec![bx(&format!("{id}_b"), lo, hi, "TOOLS/TOOLSTRIGGER")],
    )
}

fn flat(h: f64) -> Map {
    let mut m = Map::new();
    m.blocks
        .push(bx("floor", [-h, -h, -32.0], [h, h, 0.0], "DEV/FLOOR"));
    m
}

#[test]
fn buildings_fit_where_a_wall_can_be_walked_through() {
    let empty = CheckContext::default();
    for (class, key, value, fits) in [
        ("func_movelinear", "spawnflags", "8", true),
        ("func_movelinear", "spawnflags", "0", false),
        ("func_door", "spawnflags", "40", true),
        ("func_brush", "Solidity", "1", true),
        ("func_brush", "Solidity", "2", false),
    ] {
        let mut map = flat(2048.0);
        let wall = bx(
            "wall_b",
            [-900.0, -20.0, 0.0],
            [900.0, 20.0, 600.0],
            "DEV/X",
        );
        map.entities
            .push(Entity::brush("wall", class, vec![wall]).with_property(key, value));
        let got = eval0(&map, &empty, F::Be, K::Barracks, 0.0, 200.0).fits;
        assert_eq!(got, fits, "{class} {key}={value}");
    }
}

#[test]
fn trace_mask_and_building_specs_match_empires_239() {
    assert_eq!(EMPIRES_BUILD_TRACE_MASK, 0x4600_402B);
    assert_eq!(EMPIRES_BUILD_TRACE_MASK & 0x0001_0000, 0);
    let be_vf = emp_building_spec(F::Be, K::VehicleFactory);
    let nf_vf = emp_building_spec(F::Nf, K::VehicleFactory);
    assert_eq!(be_vf.collision_radius_hu, 600.0);
    assert_eq!(be_vf.collision_height_hu, 300.0);
    assert_eq!(nf_vf.collision_height_hu, 500.0);
    // Cursor height above the ground (14) plus `CollisionOffsetZ` of `scripts/buildings.txt`.
    assert_eq!(be_vf.ground_lift_hu, 24.0);
    assert!(be_vf.has_exit_front && nf_vf.has_exit_front);
    let r = emp_building_spec(F::Be, K::Refinery);
    assert!(r.requires_resource_node && r.collision_radius_hu == 240.0);
    let mg = emp_building_spec(F::Nf, K::MgTurret);
    assert_eq!((mg.collision_radius_hu, mg.ground_lift_hu), (60.0, 14.0));
    assert_eq!(K::ALL.len(), 8);
}

#[test]
fn playerclip_never_blocks_while_comm_restrict_toolsclip_water_and_props_do() {
    let empty = CheckContext::default();
    let mut map = flat(2048.0);
    assert!(eval0(&map, &empty, F::Be, K::Barracks, 0.0, 0.0).fits);
    map.blocks.push(bx(
        "pc",
        [-128.0, -128.0, 0.0],
        [128.0, 128.0, 128.0],
        "TOOLS/TOOLSPLAYERCLIP",
    ));
    assert!(eval0(&map, &empty, F::Be, K::Barracks, 0.0, 0.0).fits);

    let mut cm = flat(2048.0);
    cm.blocks.push(bx(
        "c",
        [100.0, -64.0, 0.0],
        [200.0, 64.0, 128.0],
        "TOOLS/TOOLSCLIP",
    ));
    assert_eq!(
        eval0(&cm, &empty, F::Be, K::Barracks, 0.0, 0.0).reason,
        BuildBlockReason::ClipBlocked
    );

    let mut bb = flat(2048.0);
    bb.blocks.push(bx(
        "b",
        [-64.0, -64.0, 0.0],
        [64.0, 64.0, 96.0],
        "TOOLS/TOOLSBLOCKBULLETS",
    ));
    assert_eq!(
        eval0(&bb, &empty, F::Nf, K::Armory, 0.0, 0.0).reason,
        BuildBlockReason::ClipBlocked
    );

    let mut crm = flat(2048.0);
    crm.entities
        .push(cr("cr1", [-128.0, -128.0, 0.0], [128.0, 128.0, 128.0]));
    assert_eq!(
        eval0(&crm, &empty, F::Be, K::VehicleFactory, 0.0, 0.0).reason,
        BuildBlockReason::CommRestricted
    );

    let mut wm = flat(2048.0);
    let mut wb = bx(
        "w",
        [-512.0, -512.0, -16.0],
        [512.0, 512.0, 8.0],
        "TOOLS/TOOLSNODRAW",
    );
    wb.faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .material = "NATURE/WATER_CANALS03".to_owned();
    wm.blocks.push(wb);
    assert_eq!(
        eval0(&wm, &empty, F::Be, K::Barracks, 0.0, 0.0).reason,
        BuildBlockReason::WaterBlocked
    );

    let mut pm = flat(2048.0);
    pm.entities.push(
        Entity::point("p1", "prop_static")
            .with_property("origin", "120 0 0")
            .with_property("model", "models/props/wall_test.mdl"),
    );
    let mut ctx = CheckContext::default();
    ctx.model_bounds.insert(
        "models/props/wall_test.mdl".to_owned(),
        ModelHullBounds {
            min: DVec3::new(-32.0, -32.0, 0.0),
            max: DVec3::new(32.0, 32.0, 96.0),
            static_prop_ok: true,
        },
    );
    assert_eq!(
        eval0(&pm, &ctx, F::Be, K::Barracks, 0.0, 0.0).reason,
        BuildBlockReason::ObstacleBlocked
    );
    pm.entities[0]
        .properties
        .insert("solid".to_owned(), "0".to_owned());
    assert!(eval0(&pm, &ctx, F::Be, K::Barracks, 0.0, 0.0).fits);
}

#[test]
fn ring_drop_and_refinery_resource_node_rules_work() {
    let ctx = CheckContext::default();
    let mut step = Map::new();
    step.blocks.push(bx(
        "hi",
        [-1024.0, -1024.0, -16.0],
        [200.0, 1024.0, 80.0],
        "DEV/FLOOR",
    ));
    step.blocks.push(bx(
        "lo",
        [200.0, -1024.0, -16.0],
        [1024.0, 1024.0, 0.0],
        "DEV/FLOOR",
    ));
    let drop = eval0(&step, &ctx, F::Be, K::Barracks, 0.0, 0.0);
    assert_eq!(
        (drop.fits, drop.reason),
        (false, BuildBlockReason::RingDropExceeded)
    );
    assert!((drop.max_ring_drop_hu - 80.0).abs() < 1e-4);

    let mut rm = flat(2048.0);
    assert_eq!(
        eval0(&rm, &ctx, F::Nf, K::Refinery, 0.0, 0.0).reason,
        BuildBlockReason::MissingResourceNode
    );
    rm.entities.push(
        Entity::point("res1", "emp_resource_point")
            .with_property("origin", "100 0 0")
            .with_property("Enabled", "1"),
    );
    assert!(eval0(&rm, &ctx, F::Nf, K::Refinery, 0.0, 0.0).fits);
    rm.entities
        .push(Entity::point("r0", "emp_building_imp_refinery").with_property("origin", "100 0 0"));
    assert_eq!(
        eval0(&rm, &ctx, F::Nf, K::Refinery, 0.0, 0.0).reason,
        BuildBlockReason::ResourceNodeOccupied
    );
}

#[test]
fn roof_exploit_detector_flags_and_clears_after_comm_restrict() {
    let ctx = CheckContext::default();
    let mut map = flat(2048.0);
    map.blocks.push(bx(
        "bunker_roof",
        [-512.0, -512.0, 0.0],
        [512.0, 512.0, 160.0],
        "CONCRETE/FLOOR",
    ));
    let hits = find_unrestricted_buildable_roofs(&map, &ctx);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].block_id, "bunker_roof");
    assert_eq!(
        hits[0].buildable_kinds,
        vec![K::MgTurret, K::Armory, K::Barracks]
    );
    map.entities.push(cr(
        "roof_cr",
        [-512.0, -512.0, 160.0],
        [512.0, 512.0, 288.0],
    ));
    assert!(find_unrestricted_buildable_roofs(&map, &ctx).is_empty());

    // Base ground slab at z=0 beside a sunken riverbed (-160) must NOT be flagged,
    // while an elevated bunker roof slab (160..192) on top of it MUST be detected.
    let mut river_map = Map::new();
    river_map.blocks.push(bx(
        "base_slab",
        [-1024.0, -1024.0, -32.0],
        [1024.0, 1024.0, 0.0],
        "DEV/FLOOR",
    ));
    let mut bed = bx(
        "riverbed",
        [1024.0, -1024.0, -192.0],
        [2048.0, 1024.0, -160.0],
        "NATURE/MUD",
    );
    create_displacement_on_block(&mut bed, &[], 2).unwrap();
    river_map.blocks.push(bed);
    assert!(find_unrestricted_buildable_roofs(&river_map, &ctx).is_empty());
    river_map.blocks.push(bx(
        "bunker_slab",
        [-384.0, -384.0, 160.0],
        [384.0, 384.0, 192.0],
        "CONCRETE/ROOF",
    ));
    let river_hits = find_unrestricted_buildable_roofs(&river_map, &ctx);
    assert_eq!(river_hits.len(), 1);
    assert_eq!(river_hits[0].block_id, "bunker_slab");
}

#[test]
fn heatmaps_report_pass_caution_and_blocked_classes() {
    let ctx = CheckContext::default();
    let mut map = flat(2048.0);
    let mut d = bx(
        "hill",
        [512.0, -512.0, -32.0],
        [1536.0, 512.0, 1.0],
        "NATURE/DIRT",
    );
    create_displacement_on_block(&mut d, &[], 2).unwrap();
    let g = Arc::make_mut(
        d.faces
            .iter_mut()
            .find(|f| f.displacement.is_some())
            .unwrap()
            .displacement
            .as_mut()
            .unwrap(),
    );
    let s = g.side();
    for r in 0..s {
        for c in 0..s {
            g.distances[r * s + c] = if c >= s / 2 { 320.0 } else { 0.0 };
        }
    }
    map.blocks.push(d);
    map.entities.push(cr(
        "cr_west",
        [-1600.0, -512.0, 0.0],
        [-1024.0, 512.0, 160.0],
    ));
    let bhm = compute_commander_build_heatmap(&map, &ctx, F::Be, K::Armory);
    assert!(!bhm.is_empty() && bhm.len() <= 900);
    assert!(bhm.iter().any(|x| x.class == 0) && bhm.iter().any(|x| x.class == 2));
    let shm = compute_vehicle_slope_heatmap(&map);
    assert!(!shm.is_empty() && shm.len() <= 900);
    assert!(shm.iter().any(|x| x.class == 0) && shm.iter().any(|x| x.class == 2));
}

#[test]
fn clearance_gauge_evaluates_corridor_width_height_and_slope() {
    let ctx = CheckContext::default();
    let mut m = flat(2048.0);
    m.blocks.push(bx(
        "wl",
        [-512.0, 112.0, 0.0],
        [512.0, 144.0, 200.0],
        "DEV/WALL",
    ));
    m.blocks.push(bx(
        "wr",
        [-512.0, -144.0, 0.0],
        [512.0, -112.0, 200.0],
        "DEV/WALL",
    ));
    m.blocks.push(bx(
        "rf",
        [-512.0, -144.0, 140.0],
        [512.0, 144.0, 172.0],
        "DEV/WALL",
    ));
    let chk = |p, mp: &Map| eval_clr(mp, &ctx, p, [0.0, 0.0, 0.0], [1.0, 0.0]);
    let t = chk(ClearanceVehicleProfile::HeavyTank, &m);
    assert_eq!(t.status, St::Tight);
    assert!((t.clear_width_hu - 224.0).abs() < 1e-3 && (t.clear_height_hu - 140.0).abs() < 1e-3);
    assert_eq!(
        chk(ClearanceVehicleProfile::Commander, &m).status,
        St::Blocked
    );
    assert_eq!(chk(ClearanceVehicleProfile::Apc, &m).status, St::Pass);

    // Solid prop_static boulder narrowing the corridor must reduce clear_width_hu.
    let mut pctx = CheckContext::default();
    pctx.model_bounds.insert(
        "models/props/boulder.mdl".to_owned(),
        ModelHullBounds {
            min: DVec3::new(-24.0, -24.0, 0.0),
            max: DVec3::new(24.0, 24.0, 128.0),
            static_prop_ok: true,
        },
    );
    m.entities.push(
        Entity::point("boulder", "prop_static")
            .with_property("origin", "0 80 0")
            .with_property("model", "models/props/boulder.mdl"),
    );
    let pt = eval_clr(
        &m,
        &pctx,
        ClearanceVehicleProfile::HeavyTank,
        [0.0, 0.0, 0.0],
        [1.0, 0.0],
    );
    assert_eq!(pt.status, St::Blocked);
    assert!((pt.clear_width_hu - 168.0).abs() < 1e-3);

    let mut rm = Map::new();
    let mut ramp = bx(
        "r",
        [-256.0, -256.0, -64.0],
        [256.0, 256.0, 256.0],
        "DEV/FLOOR",
    );
    ramp.faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .plane = Plane {
        normal: DVec3::new(-0.5, 0.0, 0.866_025_4).normalize(),
        distance: 0.0,
    };
    rm.blocks.push(ramp);
    let rt = chk(ClearanceVehicleProfile::HeavyTank, &rm);
    assert_eq!(rt.status, St::Blocked);
    assert!((rt.slope_deg - 30.0).abs() < 0.2);
    assert_eq!(chk(ClearanceVehicleProfile::Infantry, &rm).status, St::Pass);
}

#[test]
fn catalog_contains_all_57_empires_entities_and_biome_camo_skin_sync() {
    let ts = EMPIRES_ENTITY_TEMPLATES;
    assert_eq!(ts.len(), 57);
    assert_eq!(
        ts.iter()
            .map(|t| t.classname)
            .collect::<BTreeSet<_>>()
            .len(),
        57
    );
    assert_eq!(ts.iter().filter(|t| t.is_solid).count(), 9);
    assert_eq!(ts.iter().filter(|t| !t.is_solid).count(), 48);
    assert_eq!(
        ts.iter().filter(|t| t.category == Cat::BeBuildings).count(),
        11
    );
    assert_eq!(
        ts.iter().filter(|t| t.category == Cat::NfBuildings).count(),
        11
    );
    for t in ts {
        assert!(t.classname.starts_with("emp_"));
        if t.is_solid {
            assert!(t.default_size_hu.iter().all(|&s| s > 0.0) && !t.default_material.is_empty());
        }
        assert_eq!(t.has_vf_exit_lane, t.classname.ends_with("_vehiclefactory"));
    }
    assert_eq!(
        find_empires_template("EMP_BUILDING_NF_RADAR")
            .unwrap()
            .overlay_radius_hu,
        Some(3200.0)
    );
    assert_eq!(
        find_empires_template("emp_resource_point")
            .unwrap()
            .overlay_radius_hu,
        Some(280.0)
    );
    assert_eq!(Skin::ALL.len(), 7);
    let pairs = [
        (BiomeDressingKind::Alpine, Skin::Snow),
        (BiomeDressingKind::MountainFortress, Skin::Snow),
        (BiomeDressingKind::Canyon, Skin::Woodland),
        (BiomeDressingKind::Coast, Skin::Woodland),
        (BiomeDressingKind::Islands, Skin::Woodland),
        (BiomeDressingKind::Mesa, Skin::Desert),
    ];
    for (b, s) in pairs {
        assert_eq!(camo_skin_for_biome(b), s);
    }
    for s in Skin::ALL {
        assert_eq!(Skin::from_u8(s.as_u8()), Some(s));
        assert!(!s.label_en().is_empty() && !s.label_de().is_empty());
    }
}
