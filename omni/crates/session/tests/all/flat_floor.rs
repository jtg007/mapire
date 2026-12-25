//! Plants and roads on maps whose ground is still a plain block.

use glam::DVec2;
use omni_session::{
    BlockSpec, Command, PositionSpec, PropSpraySpec, RoadBenchSpec, Session, StarterOptions,
    snap_to_track,
};

#[test]
fn plants_and_roads_work_on_a_flat_starter() {
    let options = StarterOptions::parse("flat:medium").expect("options");
    let mut session = Session::new_from_starter(&options).expect("starter");
    let blocks = session.map().blocks.clone();
    let hut = Command::Block {
        name: None,
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute([200.0, -800.0, 0.0]),
            size: [1200.0, 400.0, 128.0],
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    };
    session.apply(&[hut]).expect("hut");

    let spec = PropSpraySpec {
        center: [800.0, -600.0],
        radius_hu: 700.0,
        ..PropSpraySpec::default()
    };
    let plants = session
        .apply(&[Command::SprayProps { spec }])
        .expect("plants");
    assert!(
        plants.created_ids.len() >= 8,
        "{}",
        plants.created_ids.len()
    );
    for id in &plants.created_ids {
        let plant = session.map().entities.iter().find(|e| &e.id == id);
        let at = plant.and_then(|e| e.origin()).expect("origin");
        assert!(at.z.abs() < 4.0, "on the floor, not on the roof: {at}");
        let inside = at.x > 200.0 && at.x < 1400.0 && at.y > -800.0 && at.y < -400.0;
        assert!(!inside, "not inside the hut: {at}");
    }

    let spec = RoadBenchSpec {
        control_points: vec![[-1500.0, 600.0], [0.0, 700.0], [1500.0, 600.0]],
        ..RoadBenchSpec::default()
    };
    let road = session
        .apply(&[Command::GradeRoadSpline { spec }])
        .expect("road");
    assert!(road.created_ids.len() >= 8);
    let on_road = snap_to_track(&session.map().entities, DVec2::new(0.0, 500.0), 400.0);
    assert!((on_road.expect("road").y - 700.0).abs() < 40.0);
    for old in &blocks {
        let now = session.map().blocks.iter().find(|b| b.id == old.id);
        assert_eq!(now.unwrap().bounds().unwrap(), old.bounds().unwrap());
    }
    // Its pieces lie on a face that exists in the exported map.
    let errors = session.run_checks().findings;
    assert!(
        !errors.iter().any(|f| f.code.contains("overlay")),
        "{errors:?}"
    );
}

#[test]
fn plants_on_terrain_keep_off_buildings_and_moods_cause_no_warnings() {
    let options = StarterOptions::parse("highlands:small").expect("options");
    let mut session = Session::new_from_starter(&options).expect("starter");
    let map = session.map();
    let ground = omni_session::sample_displacement_height_at(&map.blocks, 0.0, 0.0, None);
    let hut = Command::Block {
        name: None,
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute([-256.0, -256.0, ground.expect("terrain") - 64.0]),
            size: [512.0, 512.0, 400.0],
            material: Some("CONCRETE/CONCRETEFLOOR001A".to_owned()),
        },
    };
    session.apply(&[hut]).expect("hut");
    let spec = PropSpraySpec {
        radius_hu: 1200.0,
        spacing_hu: 120.0,
        ..PropSpraySpec::default()
    };
    let plants = session
        .apply(&[Command::SprayProps { spec }])
        .expect("plants");
    assert!(!plants.created_ids.is_empty());
    for id in &plants.created_ids {
        let plant = session.map().entities.iter().find(|e| &e.id == id);
        let at = plant.and_then(|e| e.origin()).expect("origin").truncate();
        assert!(at.abs().max_element() > 256.0, "outside the hut: {at}");
    }

    let mood = omni_session::AtmospherePreset::DuskAssault;
    session
        .apply_atmosphere_preset(mood, true, true)
        .expect("mood");
    let findings = session.run_checks().findings;
    assert!(
        !findings.iter().any(|f| f.code == "fgd_unknown_key"),
        "{findings:?}"
    );
}
