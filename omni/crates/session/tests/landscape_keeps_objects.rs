//! Ground tools leave everything usable that already stands on the map.

use omni_session::{
    Command, LandscapeArchetype, LandscapeConfig, RoadBenchSpec, Session, StarterOptions,
    sample_displacement_height_at,
};

fn starter(spec: &str) -> Session {
    Session::new_from_starter(&StarterOptions::parse(spec).expect("spec")).expect("starter")
}

fn ground(session: &Session, x: f64, y: f64) -> f64 {
    sample_displacement_height_at(&session.map().blocks, x, y, None).expect("ground")
}

fn stands(class: &str) -> bool {
    class.starts_with("emp_resource_point")
        || class.starts_with("emp_building_")
        || (class.starts_with("emp_") && class.ends_with("_commander") && !class.contains("info"))
}

#[test]
fn a_new_landscape_buries_no_vehicle_building_or_resource_point() {
    for archetype in [
        LandscapeArchetype::Canyon,
        LandscapeArchetype::Highlands,
        LandscapeArchetype::Mesa,
        LandscapeArchetype::Coast,
    ] {
        for level_ground in [true, false] {
            let mut session = starter("flat:small");
            let before = session.map().clone();
            let cfg = LandscapeConfig {
                archetype,
                terrain_material: archetype.default_material().to_owned(),
                world_min: glam::DVec2::splat(-4096.0),
                world_max: glam::DVec2::splat(4096.0),
                auto_foundation_structures: level_ground,
                ..LandscapeConfig::default()
            };
            session.insert_landscape(&cfg).expect("landscape");
            let mut seen = 0;
            for old in before.entities.iter().filter(|e| stands(&e.classname)) {
                let now = session.map().entities.iter().find(|e| e.id == old.id);
                let (was, at) = (old.origin().unwrap(), now.unwrap().origin().unwrap());
                assert_eq!(was.truncate(), at.truncate());
                // The floor of the flat map is at 0.
                let above = at.z - ground(&session, at.x, at.y);
                assert!(
                    (above - was.z).abs() < 2.0,
                    "{archetype:?}, level {level_ground}: {} was {} above the ground, now {above:.0}",
                    old.classname,
                    was.z
                );
                if level_ground && old.classname.ends_with("_commander") {
                    for (dx, dy) in [(200.0, 0.0), (-200.0, 0.0), (0.0, 200.0), (0.0, -200.0)] {
                        let slope = ground(&session, at.x + dx, at.y + dy) + above - at.z;
                        assert!(slope.abs() < 24.0, "{archetype:?}: {slope:.0} beside it");
                    }
                }
                seen += 1;
            }
            assert!(seen >= 10, "{seen}");
            session.undo().expect("undo");
            assert_eq!(session.map(), &before, "one undo step");
        }
    }
}

#[test]
fn a_road_leaves_buried_rooms_and_slopes_alone() {
    let mut session = starter("highlands:small");
    let block = |x: f64, y: f64, low: f64, high: f64| -> Command {
        serde_json::from_value(serde_json::json!({
            "cmd": "block",
            "min": [x - 128.0, y - 128.0, low],
            "max": [x + 128.0, y + 128.0, high],
            "material": "CONCRETE/CONCRETEFLOOR001A",
        }))
        .expect("block")
    };
    // One room far away, and one right below the road.
    let rooms = [(-3000.0, 3000.0), (1850.0, -1500.0)];
    let heights = rooms.map(|(x, y)| ground(&session, x, y));
    let blocks: Vec<Command> = rooms
        .iter()
        .zip(heights)
        .map(|((x, y), z)| block(*x, *y, (z - 400.0).round(), (z - 300.0).round()))
        .collect();
    session.apply(&blocks).expect("rooms");
    let spec = RoadBenchSpec {
        control_points: vec![[1500.0, -1500.0], [2200.0, -1500.0]],
        ..RoadBenchSpec::default()
    };
    session
        .apply(&[Command::GradeRoadSpline { spec }])
        .expect("road");
    let far = ground(&session, rooms[0].0, rooms[0].1);
    assert!((far - heights[0]).abs() < 0.01, "{} -> {far}", heights[0]);
    let road = ground(&session, rooms[1].0, rooms[1].1);
    assert!(
        (road - heights[1]).abs() < 128.0,
        "the road runs over the room: {} -> {road}",
        heights[1]
    );
}
