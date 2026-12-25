//! Regression tests for `Paket 6.2` (`map_zones`, `symmetry`, `economy`, `tactics`, `tactics_nav`).

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{
    ARTILLERY_WEAPONS, ArtilleryWeaponId, Block, CheckContext, Entity, Map, MapZoneCategory,
    MapZoneKind, MapZoneTeam, RushUnitClass, SymmetryMode, analyze_artillery_range,
    analyze_map_economy, analyze_rush_timing, analyze_sightlines, analyze_walkability,
    build_zone_entity_keyvalues, classify_block_zone_kind, classify_entity_zone_kind,
    map_zone_spec, measure_map_symmetry, swap_empires_faction_classname,
    swap_empires_faction_model, swap_empires_faction_properties, swap_targetname_faction_token,
    transform_angles_3d, transform_info_overlay_properties, transform_movedir_str,
    transform_point_xy, transform_yaw_deg,
};

fn build_flat_arena(size_xy: f64) -> Map {
    let mut map = Map::new();
    let h = size_xy * 0.5;
    map.blocks.push(
        Block::from_aabb(
            "ground",
            DVec3::new(-h, -h, -64.0),
            DVec3::new(h, h, 0.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .expect("ground slab"),
    );
    map
}

fn add_bases(map: &mut Map, be_xy: [f64; 2], nf_xy: [f64; 2]) {
    map.entities.push(
        Entity::point("be_cmd", "emp_imp_commander")
            .with_property("origin", format!("{} {} 16", be_xy[0], be_xy[1])),
    );
    map.entities.push(
        Entity::point("nf_cmd", "emp_nf_commander")
            .with_property("origin", format!("{} {} 16", nf_xy[0], nf_xy[1])),
    );
}

#[test]
fn map_zones_cover_all_13_specs_and_fgd_keyvalues() {
    assert_eq!(MapZoneKind::ALL.len(), 13);
    let banned_glyphs = ['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'];
    for kind in MapZoneKind::ALL {
        let spec = map_zone_spec(kind);
        assert_eq!(spec.kind, kind);
        for g in banned_glyphs {
            assert!(!spec.label_en.contains(g), "bad glyph in {}", spec.label_en);
            assert!(!spec.label_de.contains(g), "bad glyph in {}", spec.label_de);
        }
        match spec.category {
            MapZoneCategory::Clip => assert!(spec.classname.is_none()),
            MapZoneCategory::Empires | MapZoneCategory::Bot => assert!(spec.classname.is_some()),
        }
    }
    assert_eq!(MapZoneTeam::Be.swap(), MapZoneTeam::Nf);
    assert_eq!(MapZoneTeam::Nf.swap(), MapZoneTeam::Be);
    assert_eq!(MapZoneTeam::All.swap(), MapZoneTeam::All);

    let eng_be = build_zone_entity_keyvalues(MapZoneKind::EngRestrict, MapZoneTeam::Be, 0, "");
    assert_eq!(eng_be["restrictImp"], "2");
    assert_eq!(eng_be["restrictNF"], "0");
    assert_eq!(eng_be["turretRestrict"], "3");

    let inf_nf = build_zone_entity_keyvalues(MapZoneKind::InfantryRestrict, MapZoneTeam::Nf, 0, "");
    assert_eq!(inf_nf["allowBE"], "0");
    assert_eq!(inf_nf["allowNF"], "1");
    assert_eq!(inf_nf["allowScout"], "1");
    assert_eq!(inf_nf["allowEngineer"], "1");

    let hurt_be = build_zone_entity_keyvalues(MapZoneKind::TriggerHurt, MapZoneTeam::Be, 120, "");
    assert_eq!(hurt_be["spawnflags"], "16385");
    assert_eq!(hurt_be["damage"], "120");
    assert_eq!(hurt_be["damagecap"], "240");
    let hurt_nf = build_zone_entity_keyvalues(MapZoneKind::TriggerHurt, MapZoneTeam::Nf, 20, "");
    assert_eq!(hurt_nf["spawnflags"], "8193");
    assert_eq!(hurt_nf["damagecap"], "200");
    let hurt_all = build_zone_entity_keyvalues(MapZoneKind::TriggerHurt, MapZoneTeam::All, 50, "");
    assert_eq!(hurt_all["spawnflags"], "67");

    let nav_a = build_zone_entity_keyvalues(MapZoneKind::NavAvoid, MapZoneTeam::Be, 0, " tank ");
    assert_eq!(nav_a["team"], "3");
    assert_eq!(nav_a["tags"], "tank");
    assert_eq!(nav_a["start_disabled"], "0");
    let nav_b = build_zone_entity_keyvalues(MapZoneKind::NavBlocker, MapZoneTeam::All, 0, "");
    assert_eq!(nav_b["teamToBlock"], "-1");
    assert_eq!(nav_b["affectsFlow"], "1");

    let rep = build_zone_entity_keyvalues(MapZoneKind::VehicleRepair, MapZoneTeam::Nf, 0, "");
    assert_eq!(rep["BEEnabled"], "0");
    assert_eq!(rep["NFEnabled"], "1");
    assert_eq!(rep["ThinkTime"], "0");

    let sp = build_zone_entity_keyvalues(MapZoneKind::VehicleSpawn, MapZoneTeam::All, 0, "");
    assert_eq!(sp["BEEnabled"], "1");
    assert_eq!(sp["NFEnabled"], "1");

    for (id, mat, want) in [
        ("c", "TOOLS/TOOLSCLIP", Some(MapZoneKind::ClipAll)),
        ("pc", "TOOLS/TOOLSPLAYERCLIP", Some(MapZoneKind::PlayerClip)),
        (
            "bb",
            "TOOLS/TOOLSBLOCKBULLETS",
            Some(MapZoneKind::BlockBullets),
        ),
        ("w", "BRICK/BRICKWALL01", None),
    ] {
        let b = Block::from_aabb(id, DVec3::ZERO, DVec3::splat(64.0), mat).unwrap();
        assert_eq!(classify_block_zone_kind(&b), want);
    }
    for (id, cls, want) in [
        ("z", "emp_comm_restrict", Some(MapZoneKind::CommRestrict)),
        ("n", "func_nav_prefer", Some(MapZoneKind::NavPrefer)),
        ("o", "light", None),
    ] {
        assert_eq!(classify_entity_zone_kind(&Entity::point(id, cls)), want);
    }
}

#[test]
fn symmetry_transforms_swaps_overlay_and_map_measurement() {
    let center = [100.0, -50.0];
    assert_eq!(
        transform_point_xy([300.0, 50.0], SymmetryMode::Point180, center),
        [-100.0, -150.0]
    );
    assert_eq!(
        transform_point_xy([300.0, 50.0], SymmetryMode::MirrorX, center),
        [-100.0, 50.0]
    );
    assert_eq!(
        transform_point_xy([300.0, 50.0], SymmetryMode::MirrorY, center),
        [300.0, -150.0]
    );

    assert!((transform_yaw_deg(30.0, SymmetryMode::Point180) + 150.0).abs() < 1e-6);
    assert!((transform_yaw_deg(30.0, SymmetryMode::MirrorX) - 150.0).abs() < 1e-6);
    assert!((transform_yaw_deg(30.0, SymmetryMode::MirrorY) + 30.0).abs() < 1e-6);

    let a_rot = transform_angles_3d([25.0, 40.0, 15.0], SymmetryMode::Point180);
    assert!((a_rot[0] - 25.0).abs() < 1e-6);
    assert!((a_rot[1] + 140.0).abs() < 1e-6);
    assert!((a_rot[2] - 15.0).abs() < 1e-6);

    let a_mx = transform_angles_3d([0.0, 30.0, 20.0], SymmetryMode::MirrorX);
    assert!((a_mx[0]).abs() < 1e-6);
    assert!((a_mx[1] - 150.0).abs() < 1e-6);
    assert!((a_mx[2] + 20.0).abs() < 1e-6);

    assert_eq!(
        transform_movedir_str("0 90 0", SymmetryMode::MirrorY),
        "0 -90 0"
    );
    assert_eq!(
        transform_movedir_str("0 0 0", SymmetryMode::MirrorX),
        "0 180 0"
    );

    assert_eq!(
        swap_empires_faction_classname("emp_building_imp_barracks"),
        "emp_building_nf_barracks"
    );
    assert_eq!(
        swap_empires_faction_classname("emp_info_player_nf"),
        "emp_info_player_imp"
    );
    assert_eq!(
        swap_empires_faction_classname("emp_resource_point"),
        "emp_resource_point"
    );

    assert_eq!(
        swap_empires_faction_model("models/imperial/buildings/imp_wall1.mdl"),
        "models/nf/buildings/nf_wall1.mdl"
    );
    assert_eq!(
        swap_empires_faction_model("models/nf/props/nf_crateammo.mdl"),
        "models/imperial/props/imp_crateammo.mdl"
    );

    assert_eq!(
        swap_targetname_faction_token("be_gate_north"),
        "nf_gate_north"
    );
    assert_eq!(
        swap_targetname_faction_token("door_nf_inner"),
        "door_be_inner"
    );
    assert_eq!(swap_targetname_faction_token("turret_imp"), "turret_nf");

    let mut cap_props = BTreeMap::new();
    cap_props.insert("teamOwner".to_owned(), "1".to_owned());
    cap_props.insert("canNFCap".to_owned(), "1".to_owned());
    cap_props.insert("canImpCap".to_owned(), "0".to_owned());
    let cap_sw = swap_empires_faction_properties("emp_cap_point", &cap_props);
    assert_eq!(cap_sw["teamOwner"], "2");
    assert_eq!(cap_sw["canNFCap"], "0");
    assert_eq!(cap_sw["canImpCap"], "1");

    let hurt_be = build_zone_entity_keyvalues(MapZoneKind::TriggerHurt, MapZoneTeam::Be, 10, "");
    let hurt_sw = swap_empires_faction_properties("trigger_hurt", &hurt_be);
    assert_eq!(hurt_sw["spawnflags"], "8193");

    let mut nav_props = BTreeMap::new();
    nav_props.insert("teamToBlock".to_owned(), "3".to_owned());
    assert_eq!(
        swap_empires_faction_properties("func_nav_blocker", &nav_props)["teamToBlock"],
        "2"
    );

    let mut ov = BTreeMap::new();
    ov.insert("BasisOrigin".to_owned(), "200 100 32".to_owned());
    ov.insert("BasisNormal".to_owned(), "0 0 1".to_owned());
    ov.insert("BasisU".to_owned(), "1 0 0".to_owned());
    ov.insert("BasisV".to_owned(), "0 1 0".to_owned());
    ov.insert("uv0".to_owned(), "-64 -32 0".to_owned());
    ov.insert("sides".to_owned(), "12 13 14".to_owned());
    let ov_mx =
        transform_info_overlay_properties(&ov, DVec3::ZERO, SymmetryMode::MirrorX, [0.0, 0.0]);
    assert_eq!(ov_mx["BasisOrigin"], "-200 100 32");
    assert_eq!(ov_mx["BasisU"], "-1 0 0");
    assert_eq!(ov_mx["BasisV"], "0 -1 0");
    assert_eq!(ov_mx["uv0"], "-64 32 0");
    assert_eq!(ov_mx["sides"], "");

    // X-facing wall overlay under MirrorX preserves upright horizontal U and right-handed basis.
    let mut ov_wall = BTreeMap::new();
    ov_wall.insert("BasisOrigin".to_owned(), "256 64 128".to_owned());
    ov_wall.insert("BasisNormal".to_owned(), "1 0 0".to_owned());
    ov_wall.insert("BasisU".to_owned(), "0 1 0".to_owned());
    ov_wall.insert("BasisV".to_owned(), "0 0 1".to_owned());
    ov_wall.insert("uv0".to_owned(), "-32 -64 0".to_owned());
    let ov_wall_mx =
        transform_info_overlay_properties(&ov_wall, DVec3::ZERO, SymmetryMode::MirrorX, [0.0, 0.0]);
    assert_eq!(ov_wall_mx["BasisOrigin"], "-256 64 128");
    assert_eq!(ov_wall_mx["BasisNormal"], "-1 0 0");
    assert_eq!(ov_wall_mx["BasisU"], "0 1 0");
    assert_eq!(ov_wall_mx["BasisV"], "0 0 -1");
    assert_eq!(ov_wall_mx["uv0"], "-32 64 0");

    // Verify additional Empires 2.39 faction property swaps from FGD.
    let mut eng_m = BTreeMap::new();
    eng_m.insert("initialOwner".to_owned(), "3".to_owned());
    assert_eq!(
        swap_empires_faction_properties("emp_eng_map_model", &eng_m)["initialOwner"],
        "2"
    );
    let mut bot_s = BTreeMap::new();
    bot_s.insert("team".to_owned(), "2".to_owned());
    assert_eq!(
        swap_empires_faction_properties("emp_tutorial_bot_spawner", &bot_s)["team"],
        "3"
    );
    let mut preset = BTreeMap::new();
    preset.insert("teamNumber".to_owned(), "2".to_owned());
    preset.insert("chassisType".to_owned(), "3".to_owned());
    let preset_sw = swap_empires_faction_properties("emp_vehicle_preset", &preset);
    assert_eq!(preset_sw["teamNumber"], "3");
    assert_eq!(preset_sw["chassisType"], "11");
    let mut falcon = BTreeMap::new();
    falcon.insert("teamNumber".to_owned(), "2".to_owned());
    falcon.insert("chassisType".to_owned(), "7".to_owned());
    assert_eq!(
        swap_empires_faction_properties("emp_vehicle_preset", &falcon)["chassisType"],
        "7"
    );

    let mut sym_map = build_flat_arena(2048.0);
    sym_map.blocks.push(
        Block::from_aabb(
            "b_be",
            DVec3::new(-600.0, -64.0, 0.0),
            DVec3::new(-400.0, 64.0, 128.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap(),
    );
    sym_map.blocks.push(
        Block::from_aabb(
            "b_nf",
            DVec3::new(400.0, -64.0, 0.0),
            DVec3::new(600.0, 64.0, 128.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap(),
    );
    add_bases(&mut sym_map, [-800.0, 0.0], [800.0, 0.0]);
    let rep_ok = measure_map_symmetry(&sym_map, SymmetryMode::Point180, [0.0, 0.0]);
    assert!(rep_ok.is_symmetric);
    assert_eq!(rep_ok.unmatched_blocks, 0);
    assert_eq!(rep_ok.unmatched_entities, 0);
    assert_eq!(rep_ok.faction_mismatches, 0);

    // Break faction pairing by replacing NF commander with a second BE commander.
    sym_map.entities[1].classname = "emp_imp_commander".to_owned();
    let rep_bad = measure_map_symmetry(&sym_map, SymmetryMode::Point180, [0.0, 0.0]);
    assert!(!rep_bad.is_symmetric);
    assert!(rep_bad.faction_mismatches >= 1);
}

#[test]
fn symmetry_measure_catches_on_axis_bijective_and_quad_prop_mismatches() {
    // 1. Unpaired on-axis faction entity must fail symmetry.
    let mut on_axis = build_flat_arena(2048.0);
    on_axis.entities.push(
        Entity::point("ref_solo", "emp_building_imp_refinery").with_property("origin", "0 0 0"),
    );
    let r_axis = measure_map_symmetry(&on_axis, SymmetryMode::Point180, [0.0, 0.0]);
    assert!(!r_axis.is_symmetric);
    assert_eq!(r_axis.faction_mismatches, 1);

    // 2. Bijective 2-vs-1 mismatch at mirrored coordinates must report unmatched item.
    let mut dup_map = build_flat_arena(2048.0);
    for (id, min_x, max_x) in [
        ("b1", -600.0, -400.0),
        ("b2", -600.0, -400.0),
        ("n1", 400.0, 600.0),
    ] {
        dup_map.blocks.push(
            Block::from_aabb(
                id,
                DVec3::new(min_x, -64.0, 0.0),
                DVec3::new(max_x, 64.0, 128.0),
                "DEV/DEV_MEASUREWALL01A",
            )
            .unwrap(),
        );
    }
    let r_dup = measure_map_symmetry(&dup_map, SymmetryMode::MirrorX, [0.0, 0.0]);
    assert!(!r_dup.is_symmetric);
    assert_eq!(r_dup.unmatched_blocks, 1);

    // 3. QuadXY must still catch mismatched faction properties on matching classnames.
    let mut quad = Map::new();
    for (id, x, y, owner) in [
        ("q1", -400.0, -400.0, "1"),
        ("q2", 400.0, -400.0, "2"),
        ("q3", -400.0, 400.0, "2"),
        ("q4", 400.0, 400.0, "1"),
    ] {
        quad.entities.push(
            Entity::point(id, "emp_cap_point")
                .with_property("origin", format!("{x} {y} 0"))
                .with_property("teamOwner", owner)
                .with_property("canNFCap", "1")
                .with_property("canImpCap", "1"),
        );
    }
    assert!(measure_map_symmetry(&quad, SymmetryMode::QuadXY, [0.0, 0.0]).is_symmetric);
    quad.entities[3]
        .properties
        .insert("teamOwner".to_owned(), "0".to_owned());
    let r_quad = measure_map_symmetry(&quad, SymmetryMode::QuadXY, [0.0, 0.0]);
    assert!(!r_quad.is_symmetric);
    assert!(r_quad.faction_mismatches >= 1);
}

#[test]
fn economy_classifies_nodes_refineries_and_tech_timings() {
    let mut map = Map::new();
    map.entities.push(
        Entity::point("params", "emp_info_params")
            .with_property("ImpRes", "100")
            .with_property("NFRes", "100")
            .with_property("ImpReinf", "150")
            .with_property("NFReinf", "150"),
    );
    add_bases(&mut map, [-4000.0, 0.0], [4000.0, 0.0]);
    // 2 BE natural nodes (1/s each), 2 NF natural nodes (1/s each), 1 contested center node (2/s).
    for (id, x, rate) in [
        ("n_be1", -3900.0, "1"),
        ("n_be2", -3000.0, "1"),
        ("n_mid", 0.0, "2"),
        ("n_nf1", 3900.0, "1"),
        ("n_nf2", 3000.0, "1"),
    ] {
        map.entities.push(
            Entity::point(id, "emp_resource_point")
                .with_property("origin", format!("{x} 0 0"))
                .with_property("Enabled", "1")
                .with_property("ResourcesSecond", rate),
        );
    }
    map.entities.push(
        Entity::point("ref_be", "emp_building_imp_refinery")
            .with_property("origin", "-3850 0 0")
            .with_property("startBuilt", "1"),
    );
    map.entities.push(
        Entity::point("ref_nf", "emp_building_nf_refinery")
            .with_property("origin", "3850 0 0")
            .with_property("startBuilt", "1"),
    );

    let econ = analyze_map_economy(&map);
    assert_eq!(econ.total_nodes, 5);
    assert_eq!(econ.contested_nodes, 1);
    assert!((econ.contested_res_per_sec - 2.0).abs() < 1e-6);
    assert_eq!(econ.be.natural_nodes, 2);
    assert_eq!(econ.nf.natural_nodes, 2);
    assert_eq!(econ.be.built_refineries, 1);
    assert!((econ.be.opening_res_per_sec - 1.0).abs() < 1e-6);
    assert!((econ.be.total_accessible_res_per_sec - 3.0).abs() < 1e-6);
    assert!(econ.balanced);
    assert_eq!(econ.node_count_delta, 0);
    assert!(econ.res_asymmetry_pct < 1e-6);

    let b = econ.be.barracks_s.expect("barracks");
    let r = econ.be.radar_s.expect("radar");
    let v = econ.be.vf_s.expect("vf");
    let med = econ.be.med_tank_s.expect("med");
    let arty = econ.be.arty_tank_s.expect("arty");
    let heavy = econ.be.heavy_tank_s.expect("heavy");
    assert!(b < r && r < v);
    assert!(med >= r + 480.0 - 1e-6);
    assert!(arty > med);
    assert!(heavy > arty);
}

#[test]
fn tactics_artillery_sightlines_rush_and_walkability() {
    let ctx = CheckContext::default();
    assert_eq!(ARTILLERY_WEAPONS.len(), 4);

    // Flat arena spanning 24,000 HU so Ranged Artillery (16,333 HU) lands inside bounds.
    let mut map = build_flat_arena(24_000.0);
    add_bases(&mut map, [-6000.0, 0.0], [6000.0, 0.0]);
    map.entities.push(
        Entity::point("res_mid", "emp_resource_point")
            .with_property("origin", "0 0 0")
            .with_property("Enabled", "1"),
    );

    let arty_small = analyze_artillery_range(&map, &ctx, ArtilleryWeaponId::Small, None);
    let arty_ranged = analyze_artillery_range(&map, &ctx, ArtilleryWeaponId::Ranged, None);
    assert_eq!(arty_small.rings.len(), 2);
    assert_eq!(arty_small.rings[0].rim_points.len(), 36);
    assert!((arty_small.rings[0].max_flat_range_hu - 7562.5).abs() < 1e-6);
    assert!(!arty_small.can_shell_enemy_base); // 12,000 HU > 7,562.5 HU
    assert!(arty_ranged.can_shell_enemy_base); // 12,000 HU < 16,333.3 HU

    // Custom origin very close to BE base cannot hit inside minimum 85-deg range.
    let arty_close = analyze_artillery_range(
        &map,
        &ctx,
        ArtilleryWeaponId::Small,
        Some([-5900.0, 0.0, 0.0]),
    );
    assert_eq!(arty_close.rings.len(), 1);
    assert!(!arty_close.can_shell_enemy_base);

    let los_open = analyze_sightlines(&map, &ctx);
    assert!(los_open.bases_see_each_other);
    assert!((los_open.max_clear_distance_hu - 12_000.0).abs() < 1.0);

    // Add a central wall blocking sightlines between BE and NF.
    map.blocks.push(
        Block::from_aabb(
            "mid_wall",
            DVec3::new(-128.0, -6000.0, 0.0),
            DVec3::new(128.0, 6000.0, 512.0),
            "DEV/DEV_MEASUREWALL01A",
        )
        .unwrap(),
    );
    let los_blocked = analyze_sightlines(&map, &ctx);
    assert!(!los_blocked.bases_see_each_other);

    // Test rush timings & walkability on clean flat arena with a mid capture point.
    let mut nav_map = build_flat_arena(8192.0);
    add_bases(&mut nav_map, [-3000.0, 0.0], [3000.0, 0.0]);
    nav_map.entities.push(
        Entity::point("res_1", "emp_resource_point")
            .with_property("origin", "0 0 0")
            .with_property("Enabled", "1"),
    );
    nav_map.entities.push(Entity::brush(
        "cap_1",
        "emp_cap_point",
        vec![
            Block::from_aabb(
                "cap_b",
                DVec3::new(-128.0, -128.0, 0.0),
                DVec3::new(128.0, 128.0, 128.0),
                "TOOLS/TOOLSTRIGGER",
            )
            .unwrap(),
        ],
    ));
    let rush = analyze_rush_timing(&nav_map, &ctx);
    let find = |label: &str, unit: RushUnitClass| {
        rush.timings
            .iter()
            .find(|t| t.target_label == label && t.unit == unit)
            .expect("timing entry")
    };
    let jeep = find("nf_base", RushUnitClass::Jeep)
        .be_seconds
        .expect("jeep time");
    let tank = find("nf_base", RushUnitClass::HeavyTank)
        .be_seconds
        .expect("tank time");
    let inf = find("nf_base", RushUnitClass::Infantry)
        .be_seconds
        .expect("inf time");
    assert!(jeep < tank && tank < inf);

    let walk = analyze_walkability(&nav_map, &ctx);
    assert!(walk.bases_connected_vehicles);
    assert!(walk.bases_connected_infantry);
    assert!((walk.vehicle_reachable_pct - 100.0).abs() < 1e-6);
    assert!((walk.infantry_reachable_pct - 100.0).abs() < 1e-6);
    assert_eq!(walk.isolated_pockets, 0);

    // Add a disconnected high island outside the main arena -> isolated pocket detected.
    nav_map.blocks.push(
        Block::from_aabb(
            "island",
            DVec3::new(5000.0, 5000.0, -64.0),
            DVec3::new(6000.0, 6000.0, 0.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .unwrap(),
    );
    let walk_iso = analyze_walkability(&nav_map, &ctx);
    assert!(walk_iso.isolated_pockets >= 1);
    assert!(walk_iso.infantry_reachable_pct < 100.0);
}
