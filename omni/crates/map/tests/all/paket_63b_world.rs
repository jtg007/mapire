//! Paket 6.3b world tests: 3D skybox outer ring, cloud sea, `skyboxfade` overlays,
//! atmosphere finish, VIS helpers, ropes, tracktrains, and roof-aware weather.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    AtmosphereFinishConfig, Block, Entity, MAX_OVERLAY_FACES, Map, RopeChainSpec,
    SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL, SkyboxRingConfig, TracktrainSpec, VisHelperConfig,
    WeatherKind, WeatherSpec, WorldFxKind, build_3d_skybox_ring, build_roof_aware_weather,
    build_rope_chain, build_tracktrain_route, cloud_abyss_sea_material_name,
    create_displacement_on_block, plan_atmosphere_finish, plan_vis_helpers,
    sample_displacement_height_at, skybox_fade_material_name,
};

fn make_box(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn arena_with_hill_and_bunker() -> Map {
    let mut map = Map::new();
    let mut hill = make_box(
        "terrain_0",
        [-2048.0, -2048.0, -64.0],
        [2048.0, 2048.0, 0.0],
        "common/nature/blend_grass_rock_002",
    );
    let top_idx = hill
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    create_displacement_on_block(&mut hill, &[top_idx], 3).unwrap();
    let grid = Arc::make_mut(hill.faces[top_idx].displacement.as_mut().unwrap());
    let side = grid.side();
    for r in 0..side {
        for c in 0..side {
            let (fx, fy) = (
                (c as f64 / (side - 1) as f64) * 2.0 - 1.0,
                (r as f64 / (side - 1) as f64) * 2.0 - 1.0,
            );
            let d2 = fx * fx + fy * fy;
            if d2 < 0.36 {
                grid.distances[r * side + c] = 512.0 * (1.0 - d2 / 0.36);
            }
        }
    }
    map.blocks.push(hill);
    map.blocks.push(make_box(
        "bunker_floor",
        [-1536.0, -1536.0, -16.0],
        [-1024.0, -1024.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    map.blocks.push(make_box(
        "bunker_roof",
        [-1536.0, -1536.0, 144.0],
        [-1024.0, -1024.0, 160.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    map.blocks.push(make_box(
        "sky_ceil",
        [-2048.0, -2048.0, 1024.0],
        [2048.0, 2048.0, 1040.0],
        "TOOLS/TOOLSSKYBOX",
    ));
    map.entities.push(
        Entity::point("sun", "light_environment")
            .with_property("angles", "0 120 0")
            .with_property("pitch", "-35"),
    );
    map.entities.push(
        Entity::point("fog", "env_fog_controller")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("fogstart", "5000")
            .with_property("fogend", "26000")
            .with_property("fogcolor", "170 190 210")
            .with_property("fogmaxdensity", "0.80")
            .with_property("farz", "-1"),
    );
    map.entities
        .push(Entity::point("be_cmd", "emp_imp_commander").with_property("origin", "1280 1280 16"));
    map
}

#[test]
fn skybox_ring_is_sealed_undivided_with_cloud_sea_and_fade_overlays() {
    let map = arena_with_hill_and_bunker();
    let cfg = SkyboxRingConfig {
        include_abyss_cloud_sea: true,
        include_skybox_fade: true,
        include_skybox_trees: true,
        fog_color: "170 190 210".to_owned(),
        ..SkyboxRingConfig::default()
    };
    assert_eq!(
        skybox_fade_material_name(&cfg.fog_color),
        "omni_sky/skyboxfade_aabed2"
    );
    assert_eq!(
        cloud_abyss_sea_material_name(&cfg.fog_color, 1),
        "omni_sky/cloud_abyss_sea_l1_aabed2"
    );

    let out = build_3d_skybox_ring(&map, &cfg).unwrap();
    assert!(
        out.ring_tile_count >= 48 && out.cloud_layers == 2 && out.overlay_count >= 1,
        "expected 3-ring skybox output, got tiles={} clouds={} overlays={}",
        out.ring_tile_count,
        out.cloud_layers,
        out.overlay_count
    );
    assert_eq!(
        out.blocks
            .iter()
            .filter(|b| b.id.starts_with("sky3d_shell_")
                && b.faces.iter().all(|f| f.material == "TOOLS/TOOLSSKYBOX"))
            .count(),
        6
    );
    let tiles: Vec<_> = out
        .blocks
        .iter()
        .filter(|b| b.id.starts_with("sky3d_tile_"))
        .collect();
    assert_eq!(tiles.len(), out.ring_tile_count);
    for blk in &tiles {
        let d = blk
            .faces
            .iter()
            .find_map(|f| f.displacement.as_deref())
            .unwrap();
        let expected_power = if blk.id.starts_with("sky3d_tile_r3_") {
            2
        } else {
            3
        };
        let expected_verts = if expected_power == 3 { 81 } else { 25 };
        assert_eq!(
            (d.power, d.vertex_count()),
            (expected_power, expected_verts)
        );
        assert!(d.alphas.iter().all(|&a| (0.0..=255.0).contains(&a)));
    }
    // Mountain relief across the sculpted rings should rise above the border and vary organically.
    let (mut min_d, mut max_d) = (f64::INFINITY, f64::NEG_INFINITY);
    for blk in &tiles {
        let d = blk
            .faces
            .iter()
            .find_map(|f| f.displacement.as_deref())
            .unwrap();
        for &v in &d.distances {
            min_d = min_d.min(v);
            max_d = max_d.max(v);
        }
    }
    assert!(
        max_d > min_d + 20.0,
        "3D skybox rings should produce distinct mountain relief (min={min_d:.1}, max={max_d:.1})"
    );
    let cam = out
        .entities
        .iter()
        .find(|e| e.classname == "sky_camera")
        .unwrap();
    assert_eq!(cam.id, out.sky_camera_id);
    assert_eq!(
        (
            cam.properties["scale"].as_str(),
            cam.properties["fogstart"].as_str(),
            cam.properties["fogend"].as_str()
        ),
        ("16", "5000", "26000")
    );
    assert_eq!(cam.properties[SKYBOX_RING_TAG_KEY], SKYBOX_RING_TAG_VAL);
    let clouds: Vec<_> = out
        .entities
        .iter()
        .filter(|e| e.classname == "func_detail")
        .collect();
    assert_eq!(clouds.len(), 2);
    for (idx, sheet) in clouds.iter().enumerate() {
        let top = sheet.blocks[0]
            .faces
            .iter()
            .find(|f| f.plane.normal.z > 0.9)
            .unwrap();
        assert_eq!(
            top.material,
            cloud_abyss_sea_material_name(&cfg.fog_color, idx)
        );
        assert!(
            sheet.blocks[0]
                .faces
                .iter()
                .filter(|f| f.plane.normal.z <= 0.9)
                .all(|f| f.material == "TOOLS/TOOLSNODRAW")
        );
    }
    let ov = out
        .entities
        .iter()
        .find(|e| e.classname == "info_overlay")
        .unwrap();
    let ov_sides = ov.properties["sides"].split_whitespace().count();
    assert!((16..=MAX_OVERLAY_FACES).contains(&ov_sides));
    assert_eq!(ov.properties["material"], "omni_sky/skyboxfade_aabed2");
}

#[test]
fn atmosphere_finish_sets_tonemap_sun_fog_soundscapes_and_unnamed_lights() {
    let mut map = arena_with_hill_and_bunker();
    map.entities.push(
        Entity::point("sky3d_camera", "sky_camera")
            .with_property("origin", "0 0 -4096")
            .with_property("scale", "16")
            .with_property("fogstart", "312")
            .with_property("fogend", "1625"),
    );
    let plan = plan_atmosphere_finish(&map, &AtmosphereFinishConfig::default());
    let fog = plan
        .entities_to_upsert
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .unwrap();
    assert_eq!(
        (
            fog.properties["fogenable"].as_str(),
            fog.properties["spawnflags"].as_str()
        ),
        ("1", "1")
    );
    assert!(fog.properties["farz"].parse::<u32>().unwrap() >= 49_152);
    let cam = plan
        .entities_to_upsert
        .iter()
        .find(|e| e.classname == "sky_camera")
        .unwrap();
    assert_eq!(
        (
            cam.properties["fogstart"].as_str(),
            cam.properties["fogend"].as_str()
        ),
        ("5000", "26000")
    );
    assert!(
        plan.entities_to_upsert
            .iter()
            .any(|e| e.classname == "env_tonemap_controller" && e.id == "tonemap_main")
    );
    let auto = plan
        .entities_to_upsert
        .iter()
        .find(|e| e.classname == "logic_auto")
        .unwrap();
    assert_eq!(auto.connections.len(), 4);
    assert!(
        auto.connections
            .iter()
            .all(|c| c.output == "OnMapSpawn" && c.target == "tonemap_main")
    );
    assert!(
        plan.entities_to_upsert
            .iter()
            .any(|e| e.classname == "env_sun" && e.properties["angles"] == "0 120 0")
    );
    assert!(
        plan.entities_to_upsert
            .iter()
            .any(|e| e.classname == "shadow_control" && e.properties["angles"] == "55 120 0")
    );
    assert!(
        plan.indoor_soundscapes >= 1
            && plan.outdoor_soundscapes >= 1
            && plan.soundscapes.len() <= 12
    );
    assert_eq!(
        plan.soundscapes.len(),
        plan.indoor_soundscapes + plan.outdoor_soundscapes
    );
    // One outdoor soundscape reaches every corner, or a base there would stay silent.
    let reach = |e: &Entity| {
        let at = e.origin().unwrap().truncate();
        e.properties["radius"].parse::<f64>().unwrap() - at.length()
    };
    let outdoor = plan
        .soundscapes
        .iter()
        .filter(|e| e.id.starts_with("atmo_ss_outdoor"));
    assert!(outdoor.clone().all(|e| reach(e) >= 2048.0 * 0.5));
    assert!(plan.accent_light_count >= 1 && plan.accent_light_count <= 16);
    for l in &plan.accent_lights {
        assert!(
            l.classname == "light"
                && l.name.is_none()
                && !l
                    .properties
                    .keys()
                    .any(|k| k.eq_ignore_ascii_case("targetname"))
        );
    }
    assert!(
        plan.world_properties
            .iter()
            .any(|(k, v)| k == "detailvbsp" && v == "detail_omni.vbsp")
    );
}

#[test]
fn vis_helpers_bury_cores_orient_hint_plane_and_cap_visclusters() {
    let map = arena_with_hill_and_bunker();
    let plan = plan_vis_helpers(&map, &VisHelperConfig::default());
    assert!(!plan.mountain_cores.is_empty());
    let terrain = std::slice::from_ref(&map.blocks[0]);
    for core in &plan.mountain_cores {
        assert!(core.faces.iter().all(|f| f.material == "TOOLS/TOOLSNODRAW"));
        let b = core.bounds().unwrap();
        assert_eq!(
            (b.min.x.rem_euclid(16.0), b.max.z.rem_euclid(16.0)),
            (0.0, 0.0)
        );
        for sy in 0..=4 {
            let y = b.min.y + (b.max.y - b.min.y) * (sy as f64 * 0.25);
            for sx in 0..=4 {
                let x = b.min.x + (b.max.x - b.min.x) * (sx as f64 * 0.25);
                if let Some(hz) = sample_displacement_height_at(terrain, x, y, None) {
                    assert!(
                        b.max.z <= hz - 127.9,
                        "core top {} too close to {hz}",
                        b.max.z
                    );
                }
            }
        }
    }
    let hint = plan.hint_plane.as_ref().unwrap();
    let hb = hint.bounds().unwrap();
    assert!((hb.size().z - 16.0).abs() < 1e-6 && hb.min.z > 512.0 && hb.max.z < 1024.0);
    let hint_f: Vec<_> = hint
        .faces
        .iter()
        .filter(|f| f.material == "TOOLS/TOOLSHINT")
        .collect();
    assert!(hint_f.len() == 1 && hint_f[0].plane.normal.z < -0.5);
    assert_eq!(
        hint.faces
            .iter()
            .filter(|f| f.material == "TOOLS/TOOLSSKIP")
            .count(),
        5
    );
    assert!(!plan.visclusters.is_empty() && plan.visclusters.len() <= 16);
    for vc in &plan.visclusters {
        assert_eq!(vc.classname, "func_viscluster");
        assert!(vc.blocks[0].bounds().unwrap().min.z >= hb.max.z - 1e-6);
        assert!(
            vc.blocks[0]
                .faces
                .iter()
                .all(|f| f.material == "TOOLS/TOOLSTRIGGER")
        );
    }

    // Hint plane must also clear elevated commander/building point entities on flat terrain.
    let mut flat = Map::new();
    flat.blocks.push(make_box(
        "floor",
        [-1024.0, -1024.0, -16.0],
        [1024.0, 1024.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    flat.blocks.push(make_box(
        "sky_ceil",
        [-1024.0, -1024.0, 2048.0],
        [1024.0, 1024.0, 2064.0],
        "TOOLS/TOOLSSKYBOX",
    ));
    flat.entities
        .push(Entity::point("nf_cmd", "emp_nf_commander").with_property("origin", "0 0 90"));
    flat.entities
        .push(Entity::point("sky_cam", "sky_camera").with_property("origin", "0 0 1900"));
    let flat_hint = plan_vis_helpers(&flat, &VisHelperConfig::default())
        .hint_plane
        .unwrap();
    let fhb = flat_hint.bounds().unwrap();
    assert!(fhb.min.z >= 90.0 + 320.0 && fhb.max.z < 2048.0);

    // Thick sky ceiling (> 128 HU) is still detected; tight ceiling skips hint plane cleanly.
    let mut thick = flat.clone();
    thick.blocks[1] = make_box(
        "sky_ceil",
        [-1024.0, -1024.0, 2048.0],
        [1024.0, 1024.0, 2560.0],
        "TOOLS/TOOLSSKYBOX",
    );
    let thick_plan = plan_vis_helpers(&thick, &VisHelperConfig::default());
    assert!(thick_plan.hint_plane.is_some());
    assert!(thick_plan.visclusters[0].blocks[0].bounds().unwrap().max.z <= 2048.0);

    let mut tight = flat;
    tight.blocks[1] = make_box(
        "sky_ceil",
        [-1024.0, -1024.0, 256.0],
        [1024.0, 1024.0, 512.0],
        "TOOLS/TOOLSSKYBOX",
    );
    let tight_plan = plan_vis_helpers(&tight, &VisHelperConfig::default());
    assert!(tight_plan.hint_plane.is_none());
    assert!(tight_plan.visclusters.is_empty());
}

#[test]
fn fx_builders_emit_rope_chain_looping_tracktrain_and_roof_aware_weather() {
    let rope = build_rope_chain(&RopeChainSpec {
        name_prefix: "powerline".to_owned(),
        points: vec![[0.0, 0.0, 128.0], [256.0, 0.0, 144.0], [512.0, 0.0, 128.0]],
        ..RopeChainSpec::default()
    })
    .unwrap();
    assert_eq!(
        (rope.kind, rope.entities.len()),
        (WorldFxKind::RopeChain, 3)
    );
    assert_eq!(
        (
            rope.entities[0].classname.as_str(),
            rope.entities[0].properties["NextKey"].as_str()
        ),
        ("move_rope", "powerline_1")
    );
    assert_eq!(
        (
            rope.entities[1].classname.as_str(),
            rope.entities[1].properties["NextKey"].as_str()
        ),
        ("keyframe_rope", "powerline_2")
    );
    assert!(!rope.entities[2].properties.contains_key("NextKey"));

    let train = build_tracktrain_route(&TracktrainSpec {
        name_prefix: "rail".to_owned(),
        points: vec![[0.0, 0.0, 64.0], [512.0, 0.0, 64.0], [512.0, 512.0, 64.0]],
        loop_route: true,
        ..TracktrainSpec::default()
    })
    .unwrap();
    assert_eq!(
        (train.kind, train.brush_count),
        (WorldFxKind::Tracktrain, 1)
    );
    assert_eq!(
        (
            train.entities[0].classname.as_str(),
            train.entities[0].properties["target"].as_str()
        ),
        ("func_tracktrain", "rail_track_0")
    );
    assert_eq!(
        (
            train.entities[3].classname.as_str(),
            train.entities[3].properties["target"].as_str()
        ),
        ("path_track", "rail_track_0")
    );

    let weather = build_roof_aware_weather(
        &arena_with_hill_and_bunker(),
        &WeatherSpec {
            name: "storm".to_owned(),
            kind: WeatherKind::Snow,
            density: 80,
            ..WeatherSpec::default()
        },
    )
    .unwrap();
    assert_eq!(
        (weather.kind, weather.entities.len() % 3),
        (WorldFxKind::Weather, 0),
        "dense snow is stacked, the game caps a single entity"
    );
    let p = &weather.entities[0];
    assert_eq!(
        (
            p.classname.as_str(),
            p.properties["preciptype"].as_str(),
            p.properties["renderamt"].as_str()
        ),
        ("func_precipitation", "2", "80")
    );
    // The game data file knows no fall speed for this entity: writing one only causes a warning.
    assert!(p.properties.keys().all(|k| !k.contains("FallSpeed")));
    for blk in &p.blocks {
        assert!(blk.faces.iter().all(|f| f.material == "TOOLS/TOOLSTRIGGER"));
        let b = blk.bounds().unwrap();
        assert!(
            !(b.min.x < -1280.0 && b.max.x > -1280.0 && b.min.y < -1280.0 && b.max.y > -1280.0)
        );
    }
}

#[test]
fn skybox_ring_copies_directional_fog_blend_from_controller() {
    let mut map = arena_with_hill_and_bunker();
    let fog = map
        .entities
        .iter_mut()
        .find(|e| e.classname == "env_fog_controller")
        .unwrap();
    fog.properties.insert("fogblend".to_owned(), "1".to_owned());
    fog.properties
        .insert("fogcolor2".to_owned(), "14 33 51".to_owned());
    fog.properties
        .insert("fogdir".to_owned(), "0.309 0.9511 0".to_owned());
    let out = build_3d_skybox_ring(&map, &SkyboxRingConfig::default()).unwrap();
    let cam = out
        .entities
        .iter()
        .find(|e| e.classname == "sky_camera")
        .unwrap();
    assert_eq!(
        cam.properties.get("fogblend").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        cam.properties.get("fogcolor2").map(String::as_str),
        Some("14 33 51")
    );
    assert_eq!(
        cam.properties.get("fogdir").map(String::as_str),
        Some("0.309 0.9511 0")
    );
}

#[test]
fn rain_stays_out_of_a_tall_hall() {
    let slab = |id: &str, a: DVec3, b: DVec3| Block::from_aabb(id, a, b, "CONCRETE/A").unwrap();
    let mut map = Map::default();
    let wide = DVec3::new(2000.0, 1000.0, 0.0);
    map.blocks = vec![
        slab("floor", -wide - DVec3::Z * 16.0, wide),
        slab(
            "hall_roof",
            DVec3::new(-700.0, -300.0, 640.0),
            DVec3::new(700.0, 300.0, 656.0),
        ),
    ];
    let rain = build_roof_aware_weather(&map, &WeatherSpec::default()).unwrap();
    assert!((2..=8).contains(&rain.entities.len()));
    for entity in &rain.entities {
        // The game rains in the box around the whole entity.
        let bounds: Vec<_> = entity.blocks.iter().map(|b| b.bounds().unwrap()).collect();
        let min = bounds.iter().fold(DVec3::INFINITY, |m, b| m.min(b.min));
        let max = bounds.iter().fold(DVec3::NEG_INFINITY, |m, b| m.max(b.max));
        let inside = min.x < 699.0 && max.x > -699.0 && min.y < 299.0 && max.y > -299.0;
        assert!(!inside, "{min} {max}");
    }
}
