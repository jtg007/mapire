//! Regression suite for all Critical & Important bugs caught by the pre-release QA swarm:
//! - C1: Empires restriction volumes emit `TOOLS/TOOLSNODRAW` (never `TOOLS/TOOLSTRIGGER`).
//! - C2: `prepare_play_job` auto-stages referenced `omni_sky/*` materials + valid VPK textures.
//! - C3: `insert_landscape` on `StarterGround::Flat` extends `starter_sky_*` walls & avoids duplicate seal.
//! - C4: 3D skybox displacements never trigger `hidden_ground_in_hole` or pollute `terrain.h` min.
//! - C5: `structural_off_grid` Auto-Fix snaps 8-HU stamped wall pieces coherently without tearing slits.
//! - I1: Water ford-depth analysis on `coast` starter completes in `< 2 s` (spatial index).

use std::collections::BTreeMap;
use std::time::Instant;

use glam::DVec2;
use omni_commands::{BlockSpec, Command, PositionSpec};
use omni_map::{SkyboxRingConfig, TERRAIN_SEAL_NAME};
use omni_session::{
    LandscapeArchetype, LandscapeConfig, PlayRequest, Session, StarterGround, StarterOptions,
    StarterSize, terrain_query_summary_offlock,
};

#[test]
fn c1_restrict_roofs_emits_nodraw_not_trigger() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Block {
            name: Some("bunker_roof".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(-256.0, -256.0, 176.0),
                max: PositionSpec::absolute(256.0, 256.0, 192.0),
                material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
            },
        },
        Command::RestrictBuildableRoofs {
            block_ids: vec!["bunker_roof".to_owned()],
            height_hu: 192.0,
        },
    ])
    .expect("restrict roofs");

    let comm = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "emp_comm_restrict")
        .expect("emp_comm_restrict created");
    assert!(
        comm.blocks[0]
            .faces
            .iter()
            .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW")),
        "emp_comm_restrict must emit TOOLS/TOOLSNODRAW to stay invisible in Empires"
    );
}

#[test]
fn c2_prepare_play_job_auto_stages_default_3d_skybox_materials() {
    let opts = StarterOptions {
        ground: StarterGround::Landscape(LandscapeArchetype::Highlands),
        size: StarterSize::Small,
        sky: None,
        seed: 42,
        props: omni_terrain::GroundProps::of_amount(omni_terrain::PropAmount::Few),
    };
    let mut sess = Session::new_from_starter(&opts).expect("highlands starter");
    let cfg = SkyboxRingConfig {
        fog_color: "170 190 210".to_owned(),
        ..SkyboxRingConfig::default()
    };
    sess.apply(&[Command::Build3dSkyboxRing { config: cfg }])
        .expect("build 3d skybox ring");

    let mut job = sess
        .prepare_play_job(&PlayRequest::default())
        .expect("prepare play job");
    // Staging runs off-lock on the compile worker thread (not under the Session mutex).
    assert!(
        job.stage_pending_63b_assets(None)
            .expect("off-lock 6.3b staging")
    );
    let tmp_root = job.vmf_path().parent().expect("compile dir");
    let highlands_vmt = tmp_root.join("materials/omni_sky/skybox_highlands_v1.vmt");
    let fade_vmt = tmp_root.join("materials/omni_sky/skyboxfade_aabed2.vmt");
    let fade_vtf = tmp_root.join("materials/omni_sky/skyboxfade_aabed2.vtf");
    assert!(
        highlands_vmt.is_file(),
        "missing {}",
        highlands_vmt.display()
    );
    assert!(fade_vmt.is_file(), "missing {}", fade_vmt.display());
    assert!(fade_vtf.is_file(), "missing {}", fade_vtf.display());
    let text = std::fs::read_to_string(&highlands_vmt).expect("read skybox_highlands_v1.vmt");
    assert!(
        text.contains("hourpitores/grass1")
            && text.contains("silk/silk_rock_05b")
            && text.contains("$seamless_scale")
            && !text.contains("rockwall012a")
            && !text.contains("grassfloor002a"),
        "Highlands skybox_highlands_v1.vmt must match playable Highlands textures seamlessly, got:\n{text}"
    );
    let _ = std::fs::remove_dir_all(tmp_root);
}

#[test]
fn c2b_default_3d_skybox_ring_inherits_map_fog_color_for_horizon_fade() {
    let opts = StarterOptions {
        ground: StarterGround::Landscape(LandscapeArchetype::Highlands),
        size: StarterSize::Small,
        sky: Some(omni_session::AtmospherePreset::AlpineNoon),
        seed: 42,
        props: omni_terrain::GroundProps::of_amount(omni_terrain::PropAmount::Few),
    };
    let mut sess = Session::new_from_starter(&opts).expect("highlands noon starter");
    sess.apply(&[Command::Build3dSkyboxRing {
        config: SkyboxRingConfig::default(),
    }])
    .expect("build default 3d skybox ring");
    let expected_fade = omni_map::skybox_fade_material_name(
        omni_session::AtmospherePreset::AlpineNoon.spec().fog_color,
    );
    let fade_ov = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("info_overlay"))
        .expect("skyboxfade overlay");
    assert_eq!(
        fade_ov.properties.get("material").map(String::as_str),
        Some(expected_fade.as_str()),
        "default 3D skybox ring must inherit env_fog_controller fogcolor for skyboxfade"
    );

    // Switching atmosphere afterwards must also update the skyboxfade overlay color.
    sess.apply_atmosphere_preset(omni_session::AtmospherePreset::DuskAssault, true, false)
        .expect("switch to dusk");
    let dusk_fade = omni_map::skybox_fade_material_name(
        omni_session::AtmospherePreset::DuskAssault.spec().fog_color,
    );
    let fade_ov_after = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("info_overlay"))
        .expect("skyboxfade overlay after switch");
    assert_eq!(
        fade_ov_after.properties.get("material").map(String::as_str),
        Some(dusk_fade.as_str()),
        "switching atmosphere preset must resync skyboxfade overlay material"
    );
}

#[test]
fn c3_insert_landscape_on_flat_extends_sky_walls_and_avoids_duplicate_seal() {
    let opts = StarterOptions {
        ground: StarterGround::Flat,
        size: StarterSize::Small,
        sky: None,
        seed: 7,
        props: Default::default(),
    };
    let mut sess = Session::new_from_starter(&opts).expect("flat starter");
    let cfg = LandscapeConfig {
        archetype: LandscapeArchetype::Highlands,
        world_min: DVec2::new(-2048.0, -2048.0),
        world_max: DVec2::new(2048.0, 2048.0),
        synthesize_textures: false,
        auto_foundation_structures: false,
        ..LandscapeConfig::default()
    };
    sess.insert_landscape(&cfg).expect("insert landscape");

    let nodraw_slabs: Vec<_> = sess
        .map()
        .blocks
        .iter()
        .filter(|b| {
            !b.faces.iter().any(|f| f.displacement.is_some())
                && b.faces
                    .iter()
                    .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW"))
        })
        .collect();
    assert_eq!(
        nodraw_slabs.len(),
        1,
        "must emit exactly 1 terrain_seal slab (zero duplicate unnamed nodraw slab)"
    );
    let seal_bb = nodraw_slabs[0].bounds().expect("seal bounds");
    for wall_name in [
        "starter_sky_west",
        "starter_sky_east",
        "starter_sky_south",
        "starter_sky_north",
    ] {
        let wall = sess
            .map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some(wall_name))
            .unwrap_or_else(|| panic!("missing {wall_name}"));
        let wbb = wall.bounds().expect("wall bounds");
        assert!(
            wbb.min.z <= seal_bb.max.z,
            "{wall_name} bottom ({}) must reach down to terrain_seal top ({}) to prevent perimeter void leak",
            wbb.min.z,
            seal_bb.max.z
        );
    }

    let report = sess.run_checks();
    assert!(
        report.findings.iter().all(|f| f.code != "voxel_void_leak"),
        "insert_landscape on flat must remain watertight: {:?}",
        report.findings
    );
}

#[test]
fn c4_skybox_3d_ring_does_not_trigger_hidden_ground_leak_or_pollute_terrain_min() {
    let opts = StarterOptions {
        ground: StarterGround::Landscape(LandscapeArchetype::Highlands),
        size: StarterSize::Small,
        sky: None,
        seed: 42,
        props: omni_terrain::GroundProps::of_amount(omni_terrain::PropAmount::Few),
    };
    let mut sess = Session::new_from_starter(&opts).expect("highlands starter");
    sess.apply(&[Command::Build3dSkyboxRing {
        config: SkyboxRingConfig::default(),
    }])
    .expect("build 3d skybox ring");

    let tsum = terrain_query_summary_offlock(sess.map());
    assert!(
        tsum.height_min.is_some_and(|h| h > -2000.0),
        "playable terrain height_min must exclude -4096 3D skybox tiles, got {:?}",
        tsum.height_min
    );

    let before = sess.run_checks();
    assert!(
        before
            .findings
            .iter()
            .all(|f| f.code != "hidden_ground_in_hole"),
        "3D skybox tiles at z=-4096 must not trigger hidden_ground_in_hole: {:?}",
        before.findings
    );

    sess.apply_suggested_fixes(None).expect("auto_fix");
    assert!(
        sess.map()
            .blocks
            .iter()
            .any(|b| b.name.as_deref() == Some(TERRAIN_SEAL_NAME)),
        "terrain_seal must never be deleted by auto_fix"
    );
    let after = sess.run_checks();
    assert!(
        after.findings.iter().all(|f| f.code != "voxel_void_leak"),
        "auto_fix after 3D skybox must stay sealed: {:?}",
        after.findings
    );
}

#[test]
fn c5_structural_off_grid_autofix_snaps_8hu_stamped_wall_in_lockstep_without_slit() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Block {
            name: Some("wall".to_owned()),
            shape: BlockSpec::Bounds {
                min: PositionSpec::absolute(384.0, -640.0, 448.0),
                max: PositionSpec::absolute(400.0, -448.0, 576.0),
                material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
            },
        },
        Command::StampOpening {
            targets: vec!["wall".to_owned()],
            cutter_id: None,
            cutter_box: Some([[376.0, -584.0, 496.0], [408.0, -504.0, 544.0]]),
            delete_cutter: false,
            cap_material: None,
        },
    ])
    .expect("wall + 8-HU window opening");
    assert_eq!(sess.map().blocks.len(), 4);

    // Without any door inside the opening, all 4 abutting pieces snap in lockstep: 0 slits, 0 overlaps.
    sess.apply_suggested_fixes(None).expect("auto_fix");
    let bbs: Vec<_> = sess
        .map()
        .blocks
        .iter()
        .map(|b| b.bounds().expect("bounds"))
        .collect();
    // South jamb max.y MUST equal sill/lintel min.y, and sill/lintel max.y MUST equal north jamb min.y!
    let mut ys: Vec<f64> = bbs.iter().flat_map(|b| [b.min.y, b.max.y]).collect();
    ys.sort_by(f64::total_cmp);
    ys.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
    assert_eq!(
        ys,
        vec![-640.0, -592.0, -512.0, -448.0],
        "all 4 stamped wall pieces must snap coherently to 16-HU seams with zero slit: {bbs:?}"
    );
    assert!(
        sess.run_checks()
            .findings
            .iter()
            .all(|f| f.code != "structural_off_grid"),
        "zero structural_off_grid warnings should remain"
    );

    // Now test WITH a solid func_door sitting flush inside an 8-HU opening: auto_fix must neither
    // overlap the door NOR tear a slit beside it!
    let mut sess2 = Session::new_in_memory();
    sess2
        .apply(&[
            Command::Block {
                name: Some("wall".to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(384.0, -640.0, 448.0),
                    max: PositionSpec::absolute(400.0, -448.0, 576.0),
                    material: Some("CONCRETE/CONCRETEWALL001A".to_owned()),
                },
            },
            Command::StampOpening {
                targets: vec!["wall".to_owned()],
                cutter_id: None,
                cutter_box: Some([[376.0, -584.0, 448.0], [408.0, -504.0, 544.0]]),
                delete_cutter: false,
                cap_material: None,
            },
            Command::Object {
                name: Some("door".to_owned()),
                classname: "func_door".to_owned(),
                origin: None,
                properties: BTreeMap::new(),
                blocks: vec![BlockSpec::Bounds {
                    min: PositionSpec::absolute(384.0, -584.0, 448.0),
                    max: PositionSpec::absolute(400.0, -504.0, 544.0),
                    material: Some("METAL/METALDOOR001A".to_owned()),
                }],
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        ])
        .expect("wall + 8-HU door");
    let before_bbs: Vec<_> = sess2
        .map()
        .blocks
        .iter()
        .map(|b| b.bounds().unwrap())
        .collect();
    sess2
        .apply_suggested_fixes(None)
        .expect("auto_fix with door");
    let after_bbs: Vec<_> = sess2
        .map()
        .blocks
        .iter()
        .map(|b| b.bounds().unwrap())
        .collect();
    assert_eq!(
        before_bbs, after_bbs,
        "flush abutting pieces next to a fixed func_door must not shrink away and tear a slit"
    );
}

#[test]
fn i1_coast_water_depth_analysis_runs_under_two_seconds() {
    let opts = StarterOptions {
        ground: StarterGround::Landscape(LandscapeArchetype::Coast),
        size: StarterSize::Small,
        sky: None,
        seed: 42,
        props: omni_terrain::GroundProps::of_amount(omni_terrain::PropAmount::Few),
    };
    let sess = Session::new_from_starter(&opts).expect("coast starter");
    let t0 = Instant::now();
    let summary = terrain_query_summary_offlock(sess.map());
    let elapsed = t0.elapsed();
    assert!(summary.water_volumes >= 1);
    assert!(
        elapsed.as_secs_f64() < 2.0,
        "coast terrain+water depth check regressed: took {:.2}s (expected < 2.0s)",
        elapsed.as_secs_f64()
    );
}

#[test]
fn c6_all_six_biomes_stage_unique_materials_ocean_cubemaps_and_safe_overlays() {
    let cases = [
        (
            LandscapeArchetype::Highlands,
            "omni_sky/skybox_highlands_v1",
            None,
            false,
            true,
        ),
        (
            LandscapeArchetype::MountainFortress,
            "omni_sky/skybox_alpine_v1",
            Some("omni_sky/skybox_alpine_snow_v1"),
            false,
            true,
        ),
        (
            LandscapeArchetype::Canyon,
            "omni_sky/skybox_canyon_v1",
            None,
            false,
            true,
        ),
        (
            LandscapeArchetype::Mesa,
            "omni_sky/skybox_mesa_v1",
            None,
            false,
            false,
        ),
        (
            LandscapeArchetype::Coast,
            "omni_sky/skybox_coast_v1",
            None,
            true,
            true,
        ),
        (
            LandscapeArchetype::Islands,
            "omni_sky/skybox_islands_v1",
            None,
            true,
            true,
        ),
    ];
    for (arch, primary_mat, outer_mat, expect_ocean, expect_trees) in cases {
        let opts = StarterOptions {
            ground: StarterGround::Landscape(arch),
            size: StarterSize::Small,
            sky: None,
            seed: 42,
            props: omni_terrain::GroundProps::of_amount(omni_terrain::PropAmount::Few),
        };
        let mut sess = Session::new_from_starter(&opts).expect("biome starter");
        sess.apply(&[Command::Build3dSkyboxRing {
            config: SkyboxRingConfig::default(),
        }])
        .expect("3d skybox ring");
        let map = sess.map();
        let has_mat = |m: &str| {
            map.blocks
                .iter()
                .any(|b| b.faces.iter().any(|f| f.material.eq_ignore_ascii_case(m)))
        };
        assert!(has_mat(primary_mat), "{arch:?} missing {primary_mat}");
        if let Some(om) = outer_mat {
            assert!(has_mat(om), "{arch:?} missing outer {om}");
        }
        let water_strips = map
            .blocks
            .iter()
            .filter(|b| {
                b.id.starts_with("sky3d_water_sea_")
                    || b.name
                        .as_deref()
                        .is_some_and(|n| n.starts_with("sky3d_water_sea_"))
            })
            .count();
        if expect_ocean {
            assert!(
                water_strips >= 4,
                "{arch:?} must emit subdivided sky3d_water_sea_* perimeter strips (got {water_strips})"
            );
        } else {
            assert_eq!(water_strips, 0, "{arch:?} must not emit ocean strips");
        }
        let sky_trees = map
            .entities
            .iter()
            .filter(|e| {
                e.classname.eq_ignore_ascii_case("prop_static")
                    && e.properties
                        .get("_omni_63b_tag")
                        .is_some_and(|v| v == "skybox_3d_ring")
            })
            .count();
        if expect_trees {
            assert!(
                sky_trees > 0 || arch == LandscapeArchetype::Islands,
                "{arch:?} expected clustered 1:16 conifer groves"
            );
        } else {
            assert_eq!(sky_trees, 0, "{arch:?} must not place conifers");
        }
        for ov in map
            .entities
            .iter()
            .filter(|e| e.classname.eq_ignore_ascii_case("info_overlay"))
        {
            let sides = ov
                .properties
                .get("sides")
                .map_or(0, |s| s.split_whitespace().count());
            assert!(
                sides <= 28,
                "{arch:?} overlay {} has {sides} sides (must stay safely <= 28)",
                ov.id
            );
        }
        let mut job = sess
            .prepare_play_job(&PlayRequest::default())
            .expect("prepare play job");
        assert!(
            job.stage_pending_63b_assets(None)
                .expect("off-lock 6.3b staging")
        );
        let tmp_root = job.vmf_path().parent().expect("compile dir");
        let sky_dir = tmp_root.join("materials/omni_sky");
        let primary_stem = primary_mat.strip_prefix("omni_sky/").unwrap();
        assert!(
            sky_dir.join(format!("{primary_stem}.vmt")).is_file(),
            "{arch:?} did not stage {primary_stem}.vmt"
        );
        if expect_ocean {
            let has_cubemap = std::fs::read_dir(&sky_dir)
                .unwrap()
                .filter_map(Result::ok)
                .any(|e| {
                    let n = e.file_name().to_string_lossy().into_owned();
                    n.starts_with("water_cubemap_") && n.ends_with(".vtf")
                });
            assert!(
                has_cubemap,
                "{arch:?} did not stage water_cubemap_*.vtf in {sky_dir:?}"
            );
        }
        assert!(job.vmf_path().is_file());
        let _ = std::fs::remove_dir_all(tmp_root);
    }
}
