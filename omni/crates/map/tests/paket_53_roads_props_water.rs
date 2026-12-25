//! Paket 5.3 tests: track-bench spline roads & overlays, Source water / `48–64 HU` ford-vs-drown
//! / `env_cubemap` `sides` binding, smart prop snap / spray / 4-tier fades / biome & base dressing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    BiomeDressingKind, Block, DEFAULT_WATER_MATERIAL, EMPIRES_TANK_DROWN_DEPTH_HU,
    EMPIRES_TANK_SAFE_FORD_DEPTH_HU, Entity, Map, PropSpraySpec, RoadBenchSpec, WaterDepthClass,
    WaterVolumeSpec, analyze_water_ford_depths, analyze_water_ford_depths_in_map,
    bind_water_cubemaps_in_map, build_base_dressing_props, build_water_volume,
    create_displacement_on_block, ensure_face_side_ids, four_tier_fade_distances,
    grade_road_bench_on_displacements, is_banned_static_prop, is_foliage_model, is_water_material,
    sample_displacement_height_and_normal_at, smart_snap_and_fade_props,
    spray_props_on_displacements,
};

fn disp_fi(b: &Block) -> usize {
    b.faces
        .iter()
        .position(|f| f.displacement.is_some())
        .unwrap()
}

fn set_disp_z(b: &mut Block, z_fn: impl Fn(DVec3) -> f64) {
    let fi = disp_fi(b);
    let rec = b.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == fi).unwrap();
    let g = Arc::make_mut(b.faces[fi].displacement.as_mut().unwrap());
    let (pos, base) = g.eval_world_positions(&rf.vertices, rf.normal_out).unwrap();
    let s = g.side();
    for i in 0..(s * s) {
        g.set_vertex_world_pos(
            i / s,
            i % s,
            base[i],
            rf.normal_out,
            DVec3::new(pos[i].x, pos[i].y, z_fn(base[i])),
        );
    }
}

fn grid_4x4(tile: f64, z_fn: impl Fn(DVec3) -> f64) -> Vec<Block> {
    let mut blocks = Vec::with_capacity(16);
    for gy in 0..4 {
        for gx in 0..4 {
            let (x0, y0) = (gx as f64 * tile, gy as f64 * tile);
            let mut b = Block::from_aabb(
                format!("disp_{gx}_{gy}"),
                DVec3::new(x0, y0, -128.0),
                DVec3::new(x0 + tile, y0 + tile, 0.0),
                "NATURE/BLEND_GRASS_ROCK",
            )
            .unwrap();
            create_displacement_on_block(&mut b, &[], 3).unwrap();
            set_disp_z(&mut b, &z_fn);
            blocks.push(b);
        }
    }
    blocks
}

fn eval_disp(b: &Block) -> (Vec<DVec3>, Vec<f32>) {
    let fi = disp_fi(b);
    let rec = b.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == fi).unwrap();
    let g = b.faces[fi].displacement.as_ref().unwrap();
    (
        g.eval_world_positions(&rf.vertices, rf.normal_out)
            .unwrap()
            .0,
        g.alphas.clone(),
    )
}

fn disp_sids(blocks: &[Block]) -> BTreeSet<u64> {
    blocks
        .iter()
        .flat_map(|b| &b.faces)
        .filter(|f| f.displacement.is_some())
        .filter_map(|f| f.vmf_side_id)
        .collect()
}

fn prop<'a>(e: &'a Entity, k: &str) -> Option<&'a str> {
    e.properties.get(k).map(String::as_str)
}

#[test]
fn road_bench_grades_steep_hillside_flat_with_seams_alpha_and_overlays() {
    let mut blocks = grid_4x4(256.0, |bp| bp.x * 0.9 + (bp.y - 640.0) * 0.35);
    let far_arc = Arc::clone(
        blocks[0].faces[disp_fi(&blocks[0])]
            .displacement
            .as_ref()
            .unwrap(),
    );
    let spec = RoadBenchSpec {
        control_points: vec![[64.0, 640.0], [512.0, 640.0], [960.0, 640.0]],
        width_hu: 384.0,
        shoulder_hu: 112.0,
        max_grade_deg: 28.0,
        paint_road_alpha: true,
        emit_road_overlays: true,
        overlay_material: None,
        emit_cliff_overlays: true,
        cliff_overlay_material: None,
    };
    let (rep, ovs) = grade_road_bench_on_displacements(&mut blocks, &spec).unwrap();
    assert!(!rep.touched_disp_ids.is_empty());
    assert!(
        rep.max_longitudinal_grade_deg <= 28.05,
        "grade {}",
        rep.max_longitudinal_grade_deg
    );
    assert!(
        rep.max_cross_slope_deg <= 2.5,
        "cross {}",
        rep.max_cross_slope_deg
    );
    assert_eq!(rep.overlays_emitted, ovs.len());
    assert!(Arc::ptr_eq(
        &far_arc,
        blocks[0].faces[disp_fi(&blocks[0])]
            .displacement
            .as_ref()
            .unwrap()
    ));

    let mut seams: BTreeMap<(i64, i64), Vec<f64>> = BTreeMap::new();
    let mut max_alpha = 0.0_f32;
    for b in &blocks {
        let (pos, alphas) = eval_disp(b);
        for (i, &p) in pos.iter().enumerate() {
            seams
                .entry(((p.x * 100.0).round() as i64, (p.y * 100.0).round() as i64))
                .or_default()
                .push(p.z);
            if (p.y - 640.0).abs() <= 160.0 {
                max_alpha = max_alpha.max(alphas[i]);
            }
        }
    }
    assert!(max_alpha >= 230.0, "road alpha {max_alpha}");
    for (xy, zs) in seams.into_iter().filter(|(_, z)| z.len() >= 2) {
        let spread = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - zs.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(spread < 1e-4, "seam delta {spread} at {xy:?}");
    }
    let valid = disp_sids(&blocks);
    assert!(
        ovs.iter()
            .any(|e| prop(e, "material") == Some("overlays/dirttrack01a"))
    );
    assert!(
        ovs.iter()
            .any(|e| prop(e, "material") == Some("overlays/rockslide01a"))
    );
    for ov in &ovs {
        assert_eq!(ov.classname, "info_overlay");
        for k in [
            "BasisOrigin",
            "BasisNormal",
            "BasisU",
            "BasisV",
            "uv0",
            "uv1",
            "uv2",
            "uv3",
            "StartU",
            "EndU",
            "StartV",
            "EndV",
        ] {
            assert!(ov.properties.contains_key(k), "missing {k}");
        }
        let sids: Vec<u64> = prop(ov, "sides")
            .unwrap()
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        assert!(!sids.is_empty() && sids.iter().all(|id| valid.contains(id)));
    }
    let far_sid = blocks.iter().find(|b| b.id == "disp_3_3").unwrap().faces[disp_fi(&blocks[0])]
        .vmf_side_id
        .unwrap();
    let first_road = ovs.iter().find(|e| e.id == "road_ov_1").unwrap();
    let first_sids: Vec<u64> = prop(first_road, "sides")
        .unwrap()
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    assert!(
        !first_sids.contains(&far_sid),
        "road_ov_1 bound distant tile"
    );
}

#[test]
fn water_volume_cubemap_binding_shore_alpha_and_ford_depths() {
    assert!(is_water_material(DEFAULT_WATER_MATERIAL));
    assert!(is_water_material("DEV/DEV_WATER2"));
    assert!(!is_water_material("TOOLS/TOOLSNODRAW") && !is_water_material("water_lod_control"));
    assert!(!is_water_material("props/watertank01") && !is_water_material("metal/waterpipe"));
    assert!(!is_water_material("concrete/waterdam"));
    assert_eq!(
        (EMPIRES_TANK_SAFE_FORD_DEPTH_HU, EMPIRES_TANK_DROWN_DEPTH_HU),
        (48.0, 64.0)
    );

    let mut blocks = grid_4x4(256.0, |bp| -20.0 - (bp.x / 1024.0) * 80.0);
    set_disp_z(&mut blocks[0], |bp| {
        if bp.y < 64.0 {
            4.0
        } else {
            -20.0 - (bp.x / 1024.0) * 80.0
        }
    });
    let spec = WaterVolumeSpec {
        name: Some("river_main".to_owned()),
        min_xy: [0.0, 0.0],
        max_xy: [1024.0, 1024.0],
        water_z: 0.0,
        bottom_z: -160.0,
        water_material: "   ".to_owned(),
        blend_shoreline_alpha: true,
        emit_shoreline_overlays: true,
        bind_cubemaps: true,
    };
    let (wb, emitted, touched) = build_water_volume(&mut blocks, &[], &spec).unwrap();
    assert!(!touched.is_empty());
    let tops: Vec<_> = wb.faces.iter().filter(|f| f.plane.normal.z > 0.9).collect();
    assert_eq!(
        (tops.len(), tops[0].material.as_str()),
        (1, DEFAULT_WATER_MATERIAL)
    );
    let top_sid = tops[0].vmf_side_id.unwrap();
    assert!(
        wb.faces
            .iter()
            .filter(|f| f.plane.normal.z <= 0.9)
            .all(|f| f.material == "TOOLS/TOOLSNODRAW")
    );
    assert!(!disp_sids(&blocks).contains(&top_sid));
    assert!(emitted.iter().any(|e| e.classname == "water_lod_control"));
    assert!(emitted.iter().any(|e| e.classname == "info_overlay"));
    let cms: Vec<_> = emitted
        .iter()
        .filter(|e| e.classname == "env_cubemap")
        .collect();
    assert_eq!(
        (cms.len(), prop(cms[0], "sides")),
        (1, Some(top_sid.to_string().as_str()))
    );
    assert!(
        eval_disp(&blocks[0])
            .1
            .iter()
            .copied()
            .fold(0.0_f32, f32::max)
            >= 180.0
    );

    blocks.push(wb.clone());
    let a = &analyze_water_ford_depths(&blocks, 64.0)[0];
    assert!(
        a.shallow_count > 0 && a.caution_count > 0 && a.drown_count > 0 && a.max_depth_hu > 64.0
    );
    assert!(
        [
            WaterDepthClass::ShallowFord,
            WaterDepthClass::CautionZone,
            WaterDepthClass::DrownZone
        ]
        .iter()
        .all(|c| a.samples.iter().any(|s| s.class == *c))
    );

    let mut dry_island = blocks.clone();
    set_disp_z(&mut dry_island[0], |_| 32.0);
    dry_island.push(wb.clone());
    let island_a = &analyze_water_ford_depths(&dry_island, 64.0)[0];
    assert!(
        island_a
            .samples
            .iter()
            .all(|s| !(s.pos[0] < 256.0 && s.pos[1] < 256.0)),
        "dry island emitted bogus ShallowFord samples"
    );

    let mut analog = wb.clone();
    analog.faces.iter_mut().for_each(|f| f.vmf_side_id = None);
    let mut seal_blocks = dry_island[..16].to_vec();
    seal_blocks.push(
        Block::from_aabb(
            "disp_sealer_slab",
            DVec3::new(0.0, 0.0, -160.0),
            DVec3::new(1024.0, 1024.0, 64.0),
            "TOOLS/TOOLSNODRAW",
        )
        .unwrap(),
    );
    let mut analog_map = Map {
        blocks: seal_blocks,
        entities: vec![
            Entity::brush("w_ent", "func_water_analog", vec![analog]),
            Entity::point("cm_a", "env_cubemap")
                .with_property("origin", "512 512 64")
                .with_property("SIDES", "999"),
        ],
        ..Map::default()
    };
    let (au, ac) = bind_water_cubemaps_in_map(&mut analog_map);
    assert_eq!((au, ac.len()), (1, 0));
    assert!(!analog_map.entities[1].properties.contains_key("SIDES"));
    let sealed_a = analyze_water_ford_depths_in_map(&analog_map, 64.0);
    assert!(
        sealed_a.shallow_count > 0 && sealed_a.caution_count > 0 && sealed_a.drown_count > 0,
        "TOOLS/TOOLSNODRAW seal slab masked lake depth analysis: {sealed_a:?}"
    );
    // Re-running normalizes uppercase SIDES even when sid is already bound.
    let existing = analog_map.entities[1].properties.remove("sides").unwrap();
    analog_map.entities[1]
        .properties
        .insert("SIDES".to_owned(), existing.clone());
    let (au2, ac2) = bind_water_cubemaps_in_map(&mut analog_map);
    assert_eq!((au2, ac2.len()), (1, 0));
    assert!(!analog_map.entities[1].properties.contains_key("SIDES"));
    assert_eq!(
        prop(&analog_map.entities[1], "sides"),
        Some(existing.as_str())
    );

    let mut unbound = wb;
    unbound.faces.iter_mut().for_each(|f| f.vmf_side_id = None);
    let mut map = Map {
        blocks: vec![unbound],
        entities: vec![
            Entity::point("cm", "env_cubemap")
                .with_property("origin", "512 512 64")
                .with_property("SIDES", "999 42"),
        ],
        ..Map::default()
    };
    let (upd, created) = bind_water_cubemaps_in_map(&mut map);
    let sid = map.blocks[0]
        .faces
        .iter()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap()
        .vmf_side_id
        .unwrap();
    let expected: String = BTreeSet::from([42, 999, sid])
        .into_iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(!map.entities[0].properties.contains_key("SIDES"));
    assert_eq!(
        (upd, created.len(), prop(&map.entities[0], "sides")),
        (1, 0, Some(expected.as_str()))
    );
    ensure_face_side_ids(&mut map.blocks, &mut map.entities);
    assert_eq!(
        map.blocks[0]
            .faces
            .iter()
            .find(|f| f.plane.normal.z > 0.9)
            .unwrap()
            .vmf_side_id,
        Some(sid)
    );
}

#[test]
fn prop_spray_smart_snap_and_base_dressing_obey_empires_rules() {
    let mut blocks = grid_4x4(256.0, |bp| bp.x * 0.25);
    let w = WaterVolumeSpec {
        name: Some("lake".to_owned()),
        min_xy: [512.0, 0.0],
        max_xy: [1024.0, 1024.0],
        water_z: 400.0,
        bottom_z: -64.0,
        water_material: DEFAULT_WATER_MATERIAL.to_owned(),
        blend_shoreline_alpha: false,
        emit_shoreline_overlays: false,
        bind_cubemaps: false,
    };
    let lake = build_water_volume(&mut blocks, &[], &w).unwrap().0;
    blocks.push(lake);

    for (m, skin) in [
        ("models/props_foliage/lighttree04a.mdl", 0),
        ("models/canyonrocks/rockcliff_cluster02a.mdl", 0),
    ] {
        let s = PropSpraySpec {
            center: [256.0, 512.0],
            custom_model: Some(m.to_owned()),
            custom_skin: skin,
            ..PropSpraySpec::default()
        };
        assert!(spray_props_on_displacements(&blocks, &[], &s).is_err());
    }
    for biome in BiomeDressingKind::ALL {
        let s = PropSpraySpec {
            center: [256.0, 512.0],
            radius_hu: 220.0,
            spacing_hu: 96.0,
            seed: 99,
            biome,
            max_props: 12,
            ..PropSpraySpec::default()
        };
        let sp = spray_props_on_displacements(&blocks, &[], &s).unwrap();
        assert!(!sp.is_empty() && sp == spray_props_on_displacements(&blocks, &[], &s).unwrap());
        for e in &sp {
            let m = prop(e, "model").unwrap();
            assert!(!is_banned_static_prop(
                m,
                prop(e, "skin").unwrap().parse().unwrap()
            ));
            assert!(e.origin().unwrap().x < 512.0);
            let (fmin, fmax): (i32, u32) = (
                prop(e, "fademindist").unwrap().parse().unwrap(),
                prop(e, "fademaxdist").unwrap().parse().unwrap(),
            );
            if m.contains("rockcliff_cluster") {
                assert_eq!((fmin, fmax), (-1, 0), "cliff silhouette must never pop");
            } else {
                assert!(fmin > 0 && (fmax as i32) > fmin);
            }
            if is_foliage_model(m) {
                assert_eq!(
                    (prop(e, "disableselfshadowing"), prop(e, "ignorenormals")),
                    (Some("1"), Some("1"))
                );
            }
        }
    }

    let mut ents = vec![
        Entity::point("rock_1", "prop_static")
            .with_property("model", "models/common/props_foliage/lake/rocklarge_a.mdl")
            .with_property("origin", "256 256 500")
            .with_property("angles", "0 0 0"),
        Entity::point("tree_1", "prop_static")
            .with_property(
                "model",
                "models/custom/rappe/props_foliage/trees/rappe_fir01.mdl",
            )
            .with_property("origin", "256 384 500")
            .with_property("angles", "0 45 0"),
    ];
    assert_eq!(
        smart_snap_and_fade_props(&blocks, &mut ents, &[], true, true, true),
        vec!["rock_1", "tree_1"]
    );
    let sz = sample_displacement_height_and_normal_at(&blocks, 256.0, 256.0, None)
        .unwrap()
        .0;
    assert!(ents[0].origin().unwrap().z <= sz && ents[0].origin().unwrap().z >= sz - 10.0);
    assert_ne!(prop(&ents[0], "angles"), Some("0 0 0"));
    assert_eq!(
        (
            prop(&ents[1], "angles"),
            prop(&ents[1], "disableselfshadowing"),
            prop(&ents[1], "ignorenormals")
        ),
        (Some("0 45 0"), Some("1"), Some("1"))
    );
    let (efmin, efmax) = four_tier_fade_distances(260.0);
    assert_eq!(
        (prop(&ents[0], "fademindist"), prop(&ents[0], "fademaxdist")),
        (
            Some(efmin.to_string().as_str()),
            Some(efmax.to_string().as_str())
        )
    );

    assert!(!is_foliage_model("models/props/czechhedgehog.mdl"));
    let nan_spec = PropSpraySpec {
        center: [256.0, 512.0],
        radius_hu: 200.0,
        spacing_hu: 96.0,
        min_z: Some(f64::NAN),
        max_z: Some(f64::NAN),
        max_props: 8,
        ..PropSpraySpec::default()
    };
    let blocker =
        Entity::point("cmd_blk", "emp_imp_commander").with_property("origin", "256 512 64");
    let avoided = spray_props_on_displacements(&blocks, &[blocker], &nan_spec).unwrap();
    assert!(!avoided.is_empty());
    assert!(avoided.iter().all(|e| {
        e.origin()
            .unwrap()
            .truncate()
            .distance(glam::DVec2::new(256.0, 512.0))
            >= 48.0
    }));
    let flat = grid_4x4(512.0, |_| 0.0);
    let cmd =
        vec![Entity::point("be_cmd", "emp_imp_commander").with_property("origin", "1024 1024 0")];
    let dr = build_base_dressing_props(&flat, &cmd, None, 7);
    assert!(!dr.is_empty());
    for e in &dr {
        assert!(!is_banned_static_prop(prop(e, "model").unwrap(), 0));
        let d = e.origin().unwrap().truncate() - glam::DVec2::new(1024.0, 1024.0);
        assert!(
            d.x.abs() >= 128.0 && d.y.abs() >= 128.0,
            "driveway blocked: {d:?}"
        );
    }
}

#[test]
fn spray_and_base_dressing_avoid_diagonal_road_corridor() {
    let mut blocks = grid_4x4(512.0, |bp| (bp.x + bp.y) * 0.1);
    let p0 = glam::DVec2::new(256.0, 256.0);
    let p1 = glam::DVec2::new(1792.0, 1792.0);
    let spec = RoadBenchSpec {
        control_points: vec![[p0.x, p0.y], [1024.0, 1024.0], [p1.x, p1.y]],
        width_hu: 384.0,
        shoulder_hu: 128.0,
        max_grade_deg: 24.0,
        paint_road_alpha: true,
        emit_road_overlays: true,
        overlay_material: None,
        emit_cliff_overlays: false,
        cliff_overlay_material: None,
    };
    let (_, mut existing) = grade_road_bench_on_displacements(&mut blocks, &spec).unwrap();
    let dist_to_road = |p: glam::DVec2| {
        let ab = p1 - p0;
        let t = ((p - p0).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
        p.distance(p0 + ab * t)
    };
    let spray = PropSpraySpec {
        center: [1024.0, 1024.0],
        radius_hu: 768.0,
        spacing_hu: 72.0,
        seed: 77,
        max_props: 64,
        ..PropSpraySpec::default()
    };
    let sprayed = spray_props_on_displacements(&blocks, &existing, &spray).unwrap();
    assert!(!sprayed.is_empty());
    for e in &sprayed {
        let d = dist_to_road(e.origin().unwrap().truncate());
        let min_d = if prop(e, "model").is_some_and(|m| m.contains("rocklarge_")) {
            192.0 + 160.0
        } else {
            192.0
        };
        assert!(
            d >= min_d,
            "sprayed prop encroached road ({d:.1} < {min_d}): {e:?}"
        );
    }
    let boulder_spray = PropSpraySpec {
        custom_model: Some("models/common/props_foliage/lake/rocklarge_a.mdl".to_owned()),
        ..spray
    };
    let boulders = spray_props_on_displacements(&blocks, &existing, &boulder_spray).unwrap();
    assert!(!boulders.is_empty());
    for e in &boulders {
        let d = dist_to_road(e.origin().unwrap().truncate());
        assert!(d >= 192.0 + 160.0, "boulder encroached road ({d:.1} HU)");
    }
    existing.push(
        Entity::point("be_cmd_r", "emp_imp_commander").with_property("origin", "1024 1024 200"),
    );
    let base = build_base_dressing_props(&blocks, &existing, None, 13);
    for e in &base {
        let d = dist_to_road(e.origin().unwrap().truncate());
        assert!(d >= 192.0, "base prop encroached road ({d:.1} HU): {e:?}");
    }
}
