//! Critical external-tester MCP & level-design E2E regression tests:
//! - Same-PID `Session::open_into` reload never self-locks.
//! - `StarterOptions::parse` accepts `alpine` & `mountain_fortress` aliases.
//! - `stamp_opening` supports multiple openings in the same wall by wall name in one batch.
//! - `build_recipe("retaining_wall")` emits 0 `vis_splitter_brushes` & 0 `structural_off_grid`.
//! - `narrow_vehicle_passage` ignores 1:16 3D skybox tiles.
//! - `apply_atmosphere_finish` places outdoor `env_soundscape` entities above playable terrain.
//! - `sculpt_displacement` (`Lower`) automatically lowers `terrain_seal` (0 `hidden_ground_in_hole`).
//! - `create_water_volume` emits native Empires `desert/shore_wave_001` strictly within water bounds.
//! - `FindQuery` `offset` pagination covers all matches without overlap.

use omni_map::{
    AtmosphereFinishConfig, SculptBrushKind, SculptStrokeSpec, SkyboxRingConfig, WaterVolumeSpec,
    sample_displacement_height_at,
};
use omni_session::{
    BlockSpec, BuildRecipeKind, Command, FindKind, FindQuery, PositionSpec, Session, StarterOptions,
};

#[test]
fn alpine_alias_and_same_pid_reopen_and_find_offset_pagination() {
    let alpine = StarterOptions::parse("alpine:small:noon:77:props=none").expect("alpine alias");
    let fortress =
        StarterOptions::parse("fortress:small:noon:77:props=none").expect("fortress slug");
    let mf = StarterOptions::parse("mountain_fortress:small:noon:77:props=none")
        .expect("mountain_fortress alias");
    assert_eq!(alpine, fortress);
    assert_eq!(mf, fortress);

    let tmp = std::env::temp_dir().join(format!("omni_mcp_tester_reg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let proj = tmp.join("reopen_self.mapire");
    let mut sess = Session::new_from_starter_in(&alpine, &proj).expect("starter project");
    let orig_blocks = sess.map().blocks.len();
    let orig_ents = sess.map().entities.len();

    // Re-opening the currently held project directory must NOT self-lock on our own PID.
    sess.open_into(&proj).expect("same-PID reload must succeed");
    assert_eq!(sess.map().blocks.len(), orig_blocks);
    assert_eq!(sess.map().entities.len(), orig_ents);
    drop(sess);
    let _ = std::fs::remove_dir_all(&tmp);
    let sess = Session::new_from_starter(&alpine).expect("starter mem");

    // `FindQuery.offset` must paginate cleanly through all matching entities without duplicates.
    let p1 = sess.find(&FindQuery {
        kind: Some(FindKind::Entity),
        q: Some("emp_".to_owned()),
        limit: Some(5),
        offset: Some(0),
        ..FindQuery::default()
    });
    let p2 = sess.find(&FindQuery {
        kind: Some(FindKind::Entity),
        q: Some("emp_".to_owned()),
        limit: Some(5),
        offset: Some(5),
        ..FindQuery::default()
    });
    assert!(p1.total > 5, "starter must have >5 emp_ entities");
    assert_eq!(p1.items.len(), 5);
    assert_eq!(p2.items.len(), 5);
    for a in &p1.items {
        assert!(
            p2.items.iter().all(|b| b.id != a.id),
            "paginated find pages must be disjoint: dup {}",
            a.id
        );
    }
}

#[test]
fn stamp_opening_supports_multiple_openings_in_same_wall_name() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Block {
            name: Some("bunker_wall_s".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(-208.0, 320.0, 192.0),
                max: PositionSpec::absolute(208.0, 336.0, 320.0),
                material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            },
        },
        Command::StampOpening {
            targets: vec!["bunker_wall_s".to_owned()],
            cutter_id: None,
            cutter_box: Some([[-48.0, 312.0, 192.0], [48.0, 344.0, 288.0]]),
            delete_cutter: false,
            cap_material: None,
        },
        Command::StampOpening {
            targets: vec!["bunker_wall_s".to_owned()],
            cutter_id: None,
            cutter_box: Some([[80.0, 312.0, 232.0], [176.0, 344.0, 280.0]]),
            delete_cutter: false,
            cap_material: None,
        },
    ])
    .expect("two stamp_opening cuts on same wall name in one batch must succeed");

    let wall_pieces: Vec<_> = sess
        .map()
        .blocks
        .iter()
        .filter(|b| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with("bunker_wall_s."))
        })
        .collect();
    assert!(
        wall_pieces.len() >= 5,
        "expected >= 5 wall fragments with preserved prefix, got {}",
        wall_pieces.len()
    );
}

#[test]
fn retaining_wall_water_sculpt_skybox_and_soundscapes_pass_cleanly() {
    let opts = StarterOptions::parse("highlands:small:noon:77:props=none").expect("opts");
    let mut sess = Session::new_from_starter(&opts).expect("starter");

    // 1. Retaining wall + deep sculpt lower + water volume + 3D skybox + atmosphere finish.
    sess.apply(&[
        Command::BuildRecipe {
            name: Some("west_retainer".to_owned()),
            recipe: BuildRecipeKind::RetainingWall,
            origin: PositionSpec::absolute(-768.0, 0.0, 176.0),
            yaw_deg: 90.0,
            width_hu: None,
            length_hu: Some(384.0),
            height_hu: Some(128.0),
            material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
        },
        Command::SculptDisplacement {
            stroke: SculptStrokeSpec {
                brush: SculptBrushKind::Lower,
                samples: vec![[-640.0, 448.0, 176.0], [-576.0, 512.0, 176.0]],
                radius_hu: 256.0,
                strength_hu: 72.0,
                falloff: 0.6,
                target_z: None,
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            },
            auto_stitch: true,
            reground_entities: true,
        },
        Command::CreateWaterVolume {
            spec: WaterVolumeSpec {
                name: Some("flank_pond".to_owned()),
                min_xy: [-832.0, 256.0],
                max_xy: [-448.0, 640.0],
                water_z: 160.0,
                bottom_z: 0.0,
                water_material: "NATURE/WATER_CANALS03".to_owned(),
                blend_shoreline_alpha: true,
                emit_shoreline_overlays: true,
                bind_cubemaps: true,
            },
        },
        Command::Build3dSkyboxRing {
            config: SkyboxRingConfig::default(),
        },
        Command::ApplyAtmosphereFinish {
            config: AtmosphereFinishConfig::default(),
        },
    ])
    .expect("apply full world pipeline");

    let report = sess.run_checks();
    for bad in [
        "vis_splitter_brushes",
        "structural_off_grid",
        "narrow_vehicle_passage",
        "hidden_ground_in_hole",
    ] {
        assert!(
            report.findings.iter().all(|f| f.code != bad),
            "unexpected Guardian finding `{bad}`: {:?}",
            report.findings
        );
    }

    // Native Empires shore overlays only (never HL2 broken overlays/shorewave001a) & inside water XY.
    for ent in sess
        .map()
        .entities
        .iter()
        .filter(|e| e.classname == "info_overlay" && e.id.contains("shore_ov"))
    {
        let mat = ent
            .properties
            .get("material")
            .map(String::as_str)
            .unwrap_or("");
        assert_eq!(mat, "desert/shore_wave_001", "must use native Empires wave");
        let o = ent.origin().expect("overlay origin");
        assert!(
            o.x >= -832.0 && o.x <= -448.0 && o.y >= 256.0 && o.y <= 640.0,
            "shore overlay spilled outside water volume: {o:?}"
        );
    }

    // Outdoor soundscapes must sit strictly above playable terrain (never buried at -304 HU).
    let outdoor_ss: Vec<_> = sess
        .map()
        .entities
        .iter()
        .filter(|e| {
            e.classname == "env_soundscape"
                && e.properties
                    .get("soundscape")
                    .is_some_and(|s| s == "emp_alpine_wind")
        })
        .collect();
    assert!(!outdoor_ss.is_empty(), "expected outdoor soundscapes");
    for ent in outdoor_ss {
        let o = ent.origin().expect("soundscape origin");
        let gz = sample_displacement_height_at(&sess.map().blocks, o.x, o.y, None).unwrap_or(0.0);
        assert!(
            o.z > gz + 32.0,
            "outdoor soundscape {} buried under terrain: z={} <= ground {}",
            ent.id,
            o.z,
            gz
        );
    }
}
