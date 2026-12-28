//! Paket 6.3b atomic command tests: `Build3dSkyboxRing`, `ApplyAtmosphereFinish`,
//! `PlaceVisHelpers`, and `PlaceWorldFx` (execute, idempotency, and byte-identical Undo/Redo).

use std::collections::BTreeSet;
use std::sync::Arc;

use omni_commands::{
    AtmosphereFinishConfig, BlockSpec, Command, History, PositionSpec, RopeChainSpec,
    SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL, SkyboxRingConfig, TracktrainSpec, VisHelperConfig,
    WaterVolumeSpec, WeatherKind, WeatherSpec, WorldFxSpec, canonical_map_hash,
};
use omni_map::{DisplacementGrid, Map};

fn blk(name: &str, min: [f64; 3], max: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(min[0], min[1], min[2]),
            max: PositionSpec::absolute(max[0], max[1], max[2]),
            material: Some(mat.to_owned()),
        },
    }
}

fn build_arena_history() -> History {
    let cmds = [
        blk(
            "arena_floor",
            [-2048., -2048., -64.],
            [2048., 2048., 0.],
            "nature/grassfloor002a",
        ),
        blk(
            "arena_sky_ceil",
            [-2048., -2048., 1024.],
            [2048., 2048., 1088.],
            "TOOLS/TOOLSSKYBOX",
        ),
        blk(
            "bunker_floor",
            [-256., -256., 0.],
            [256., 256., 16.],
            "concrete/concretefloor001a",
        ),
        blk(
            "bunker_roof",
            [-256., -256., 160.],
            [256., 256., 192.],
            "concrete/concretewall001a",
        ),
        blk(
            "ridge_tile",
            [512., 512., 0.],
            [1536., 1536., 64.],
            "nature/grassfloor002a",
        ),
    ];
    let (h, _) = History::new(Map::new()).apply(&cmds).expect("build arena");
    let mut map = h.map().clone();
    let ridge = map
        .blocks
        .iter_mut()
        .find(|b| b.name.as_deref() == Some("ridge_tile"))
        .unwrap();
    let top = ridge
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let mut grid = DisplacementGrid::flat(2, [512.0, 512.0, 64.0]).expect("disp");
    let side = grid.side();
    for r in 1..side - 1 {
        for c in 1..side - 1 {
            grid.distances[r * side + c] = 560.0;
        }
    }
    top.displacement = Some(Arc::new(grid));
    History::new(map)
}

#[test]
fn skybox_ring_is_idempotent_with_undivided_fog_and_exact_undo_redo() {
    let h0 = build_arena_history();
    let hash0 = canonical_map_hash(h0.map());
    let cmd = Command::Build3dSkyboxRing {
        config: SkyboxRingConfig {
            include_abyss_cloud_sea: true,
            include_skybox_fade: true,
            ..SkyboxRingConfig::default()
        },
    };
    let (h1, out1) = h0.apply(std::slice::from_ref(&cmd)).expect("first ring");
    let hash1 = canonical_map_hash(h1.map());
    let sky_blocks = h1
        .map()
        .blocks
        .iter()
        .filter(|b| b.name.as_deref().is_some_and(|n| n.starts_with("sky3d_")))
        .count();
    let sky_ents = h1
        .map()
        .entities
        .iter()
        .filter(|e| {
            e.properties.get(SKYBOX_RING_TAG_KEY).map(String::as_str) == Some(SKYBOX_RING_TAG_VAL)
        })
        .count();
    assert!(
        sky_blocks >= 90,
        "3-ring 3D skybox must emit 6 shell slabs + >= 84 displacement tiles (got {sky_blocks})"
    );
    assert!(
        sky_ents >= 4,
        "3-ring 3D skybox must emit sky_camera + 2 cloud sheets + fade overlays (got {sky_ents})"
    );

    let (h2, out2) = h1.apply(&[cmd]).expect("second ring");
    assert_eq!(out2.deleted_ids.len(), sky_blocks + sky_ents);
    assert_eq!(out2.created_ids.len(), out1.created_ids.len());
    assert_eq!(
        h2.map()
            .entities
            .iter()
            .filter(|e| e.classname == "sky_camera")
            .count(),
        1
    );
    assert_eq!(canonical_map_hash(h2.undo().unwrap().map()), hash1);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);
    assert_eq!(
        canonical_map_hash(h1.undo().unwrap().redo().unwrap().map()),
        hash1
    );
}

#[test]
fn atmosphere_finish_upserts_idempotently_and_syncs_undivided_sky_camera() {
    let (h0, _) = build_arena_history()
        .apply(&[Command::Build3dSkyboxRing {
            config: SkyboxRingConfig::default(),
        }])
        .expect("ring");
    let hash0 = canonical_map_hash(h0.map());
    let cmd = Command::ApplyAtmosphereFinish {
        config: AtmosphereFinishConfig::default(),
    };
    let (h1, out1) = h0.apply(std::slice::from_ref(&cmd)).expect("first atmo");
    let hash1 = canonical_map_hash(h1.map());
    assert!(out1.modified_ids.iter().any(|id| id == "world"));
    assert_eq!(
        h1.map()
            .world_properties
            .get("detailvbsp")
            .map(String::as_str),
        Some("detail_omni.vbsp")
    );
    let fog = h1
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .unwrap();
    let sky = h1
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "sky_camera")
        .unwrap();
    assert!(fog.properties["farz"].parse::<u32>().unwrap() >= 49_152);
    assert_eq!(
        fog.properties.get("fogenable").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        fog.properties.get("spawnflags").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        sky.properties.get("fogstart"),
        fog.properties.get("fogstart")
    );
    assert_eq!(sky.properties.get("fogend"), fog.properties.get("fogend"));

    let lights: Vec<_> = h1
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "light")
        .collect();
    assert!(!lights.is_empty());
    assert!(
        lights
            .iter()
            .all(|l| !l.properties.contains_key("targetname"))
    );

    let (h2, _) = h1.apply(std::slice::from_ref(&cmd)).expect("second atmo");
    assert_eq!(h2.map().entities.len(), h1.map().entities.len());
    let autos: Vec<_> = h2
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "logic_auto")
        .collect();
    assert_eq!((autos.len(), autos[0].connections.len()), (1, 4));
    assert_eq!(canonical_map_hash(h2.undo().unwrap().map()), hash1);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);
    assert_eq!(
        canonical_map_hash(h1.undo().unwrap().redo().unwrap().map()),
        hash1
    );

    // Existing env_tonemap_controller targetname is preserved and targeted by logic_auto.
    let (h_custom, _) = h0
        .apply(&[Command::Object {
            name: Some("my_tonemap".to_owned()),
            classname: "env_tonemap_controller".to_owned(),
            origin: Some(PositionSpec::absolute(0.0, 0.0, 128.0)),
            properties: std::collections::BTreeMap::from([(
                "targetname".to_owned(),
                "my_tonemap".to_owned(),
            )]),
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("custom tonemap");
    let (h_tc, _) = h_custom.apply(&[cmd]).expect("atmo with custom tonemap");
    let tc = h_tc
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_tonemap_controller")
        .unwrap();
    let auto = h_tc
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "logic_auto")
        .unwrap();
    assert_eq!(tc.properties["targetname"], "my_tonemap");
    assert!(auto.connections.iter().all(|c| c.target == "my_tonemap"));
}

#[test]
fn vis_helpers_and_world_fx_replace_or_coexist_with_exact_undo_redo() {
    let h0 = build_arena_history();
    let hash0 = canonical_map_hash(h0.map());
    let vis_cmd = Command::PlaceVisHelpers {
        config: VisHelperConfig::default(),
    };
    let (h1, out_v1) = h0.apply(std::slice::from_ref(&vis_cmd)).expect("vis 1");
    assert!(!out_v1.created_ids.is_empty());
    let hash1 = canonical_map_hash(h1.map());
    assert!(h1.map().blocks.iter().any(|b| {
        b.name
            .as_deref()
            .is_some_and(|n| n.starts_with("vis_core_") || n == "vis_hint_plane")
    }));
    assert!(
        h1.map()
            .entities
            .iter()
            .any(|e| e.classname == "func_viscluster")
    );
    let (h2, _) = h1.apply(&[vis_cmd]).expect("vis 2");
    assert_eq!(
        (h2.map().blocks.len(), h2.map().entities.len()),
        (h1.map().blocks.len(), h1.map().entities.len())
    );
    assert_eq!(canonical_map_hash(h2.undo().unwrap().map()), hash1);
    assert_eq!(canonical_map_hash(h1.undo().unwrap().map()), hash0);

    let weather_cmd = Command::PlaceWorldFx {
        spec: WorldFxSpec::Weather(WeatherSpec {
            kind: WeatherKind::Snow,
            ..WeatherSpec::default()
        }),
    };
    let rope_cmd = Command::PlaceWorldFx {
        spec: WorldFxSpec::RopeChain(RopeChainSpec {
            points: vec![[0.0, 0.0, 256.0], [256.0, 0.0, 256.0]],
            ..RopeChainSpec::default()
        }),
    };
    let train_cmd = Command::PlaceWorldFx {
        spec: WorldFxSpec::Tracktrain(TracktrainSpec {
            points: vec![[-256.0, -512.0, 128.0], [256.0, -512.0, 128.0]],
            ..TracktrainSpec::default()
        }),
    };
    let (once, _) = h0.apply(std::slice::from_ref(&weather_cmd)).expect("rain");
    let rains = |h: &History| {
        let all = h.map().entities.iter();
        all.filter(|e| e.classname == "func_precipitation").count()
    };
    let (hw1, _) = h0
        .apply(&[
            weather_cmd.clone(),
            weather_cmd,
            rope_cmd.clone(),
            rope_cmd,
            train_cmd.clone(),
            train_cmd,
        ])
        .expect("world fx batch");
    let hash_fx = canonical_map_hash(hw1.map());
    let cnt = |cls: &str| {
        hw1.map()
            .entities
            .iter()
            .filter(|e| e.classname == cls)
            .count()
    };
    assert_eq!(
        (
            cnt("func_precipitation"),
            cnt("move_rope"),
            cnt("func_tracktrain")
        ),
        (rains(&once), 2, 2),
        "placing the weather again replaces it"
    );
    // The default density draws two layers of flakes.
    assert!(rains(&once) >= 2 && rains(&once) % 2 == 0);
    let named: Vec<_> = hw1
        .map()
        .entities
        .iter()
        .filter_map(|e| e.properties.get("targetname"))
        .collect();
    assert_eq!(
        named.len(),
        named.iter().copied().collect::<BTreeSet<_>>().len()
    );

    let undone = hw1.undo().expect("undo fx");
    assert_eq!(canonical_map_hash(undone.map()), hash0);
    assert_eq!(canonical_map_hash(undone.redo().unwrap().map()), hash_fx);
}

#[test]
fn new_water_pushes_the_open_air_zone_up_in_the_same_undo_step() {
    let (start, _) = build_arena_history()
        .apply(&[Command::PlaceVisHelpers {
            config: VisHelperConfig::default(),
        }])
        .expect("vis helpers");
    let zones = |h: &History| -> Vec<(f64, f64)> {
        h.map()
            .entities
            .iter()
            .filter(|e| e.classname == "func_viscluster")
            .map(|e| e.blocks[0].bounds().unwrap())
            .map(|a| (a.min.z, a.max.z))
            .collect()
    };
    let before = zones(&start);
    let (bottom, top) = before[0];
    let water_z = bottom + 64.0;
    assert!(top - water_z > 64.0, "the arena has room above the lake");
    let lake = WaterVolumeSpec {
        name: Some("high_lake".to_owned()),
        min_xy: [-256.0, -256.0],
        max_xy: [256.0, 256.0],
        water_z,
        bottom_z: bottom - 64.0,
        water_material: "NATURE/WATER_CANALS03".to_owned(),
        blend_shoreline_alpha: false,
        emit_shoreline_overlays: false,
        bind_cubemaps: false,
    };
    let (wet, _) = start
        .apply(&[Command::CreateWaterVolume { spec: lake }])
        .expect("water");
    let raised = zones(&wet).iter().filter(|z| z.0 >= water_z).count();
    assert!(raised > 0, "{:?}", zones(&wet));
    assert_eq!(zones(&wet.undo().expect("undo")), before);
}
