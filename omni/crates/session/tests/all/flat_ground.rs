//! What becomes of the flat floor of a starting map when it gets a landscape or a river.

use glam::DVec2;
use omni_session::{
    Command, LandscapeArchetype, LandscapeConfig, RoadBenchSpec, Session, StarterOptions,
    flat_floor_area, flat_floor_to_terrain_cmds, sample_displacement_height_at,
};

fn starter(spec: &str) -> Session {
    Session::new_from_starter(&StarterOptions::parse(spec).expect("spec")).expect("starter")
}

fn terrain_height(session: &Session, p: DVec2) -> Option<f64> {
    sample_displacement_height_at(&session.map().blocks, p.x, p.y, None)
}

/// Top of the floor block below `p`.
fn floor_height(session: &Session, p: DVec2) -> Option<f64> {
    let floors = session.map().blocks.iter();
    floors
        .filter(|b| omni_map::is_starter_floor_block(b))
        .filter_map(|b| b.bounds().ok())
        .find(|bb| p.cmpgt(bb.min.truncate()).all() && p.cmplt(bb.max.truncate()).all())
        .map(|bb| bb.max.z)
}

fn landscape(half: f64) -> LandscapeConfig {
    LandscapeConfig {
        world_min: DVec2::splat(-half),
        world_max: DVec2::splat(half),
        auto_foundation_structures: true,
        ..LandscapeConfig::default()
    }
}

fn grid(half: f64) -> impl Iterator<Item = DVec2> {
    let step = half / 6.0;
    (0..144).map(move |i| {
        DVec2::new(
            (f64::from(i % 12) - 5.5) * step,
            (f64::from(i / 12) - 5.5) * step,
        )
    })
}

#[test]
fn the_floor_stays_around_a_landscape_that_is_smaller_than_the_map() {
    for archetype in LandscapeArchetype::ALL {
        let mut session = starter("flat:small");
        let before = session.map().clone();
        let cfg = LandscapeConfig {
            archetype,
            terrain_material: archetype.default_material().to_owned(),
            ..landscape(2048.0)
        };
        session.insert_landscape(&cfg).expect("landscape");

        // Everywhere on the map is something to stand on, and it is never both.
        for p in grid(4096.0) {
            let inside = p.abs().max_element() < 2048.0;
            assert_eq!(terrain_height(&session, p).is_some(), inside, "{p}");
            let floor = floor_height(&session, p);
            assert_eq!(floor, (!inside).then_some(0.0), "{archetype:?} {p}");
        }
        // The landscape has hills and ends level at the floor.
        let heights: Vec<f64> = grid(2048.0)
            .filter_map(|p| terrain_height(&session, p))
            .collect();
        let (low, high) = heights
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), z| (a.min(*z), b.max(*z)));
        assert!(high - low > 120.0, "{archetype:?}: {low:.0} to {high:.0}");
        for i in -8..=8 {
            let along = f64::from(i) * 255.0;
            for p in [
                DVec2::new(along, 2047.9),
                DVec2::new(along, -2047.9),
                DVec2::new(2047.9, along),
                DVec2::new(-2047.9, along),
            ] {
                let z = terrain_height(&session, p).expect("terrain");
                assert!(z.abs() < 1.0, "{archetype:?}: step of {z:.1} at {p}");
            }
        }
        session.undo().expect("undo");
        assert_eq!(session.map(), &before, "one undo step");
    }
}

#[test]
fn a_landscape_as_large_as_the_map_replaces_the_floor() {
    let mut session = starter("flat:small");
    let (lo, hi) = flat_floor_area(session.map()).expect("floor");
    assert_eq!((lo, hi), (DVec2::splat(-4096.0), DVec2::splat(4096.0)));
    session
        .insert_landscape(&landscape(4096.0))
        .expect("landscape");
    assert_eq!(flat_floor_area(session.map()), None);
    for p in grid(4096.0) {
        assert!(terrain_height(&session, p).is_some(), "{p}");
    }
    // Mountains close the map all around, also behind the bases, which stand on level ground.
    for i in -16..=16 {
        let along = f64::from(i) * 255.0;
        for p in [
            DVec2::new(along, 4095.0),
            DVec2::new(along, -4095.0),
            DVec2::new(4095.0, along),
            DVec2::new(-4095.0, along),
        ] {
            let z = terrain_height(&session, p).expect("terrain");
            assert!(z > 200.0, "gap at {p}: {z:.0}");
        }
    }
    let buildings = session.map().entities.iter();
    let buildings: Vec<_> = buildings
        .filter(|e| e.classname.starts_with("emp_building_"))
        .filter_map(|e| e.origin())
        .collect();
    assert_eq!(buildings.len(), 4);
    for at in buildings {
        for side in [DVec2::X, DVec2::NEG_X, DVec2::Y, DVec2::NEG_Y] {
            let p = at.truncate() + side * 320.0;
            let z = terrain_height(&session, p).expect("terrain");
            assert!((z - at.z).abs() < 1.0, "{z:.0} beside the building at {at}");
        }
    }
}

#[test]
fn a_flat_floor_becomes_terrain_without_any_visible_change() {
    let spec = "flat:small";
    let mut session = starter(spec);
    let road = RoadBenchSpec {
        control_points: vec![[-1500.0, 600.0], [1500.0, 600.0]],
        ..RoadBenchSpec::default()
    };
    session
        .apply(&[Command::GradeRoadSpline { spec: road }])
        .expect("road");
    let before = session.map().clone();
    let half = flat_floor_area(&before).expect("floor").1.x;
    let ground = |m: &omni_session::Map| {
        let top = m
            .blocks
            .iter()
            .find(|b| omni_map::is_starter_floor_block(b) || omni_map::block_has_displacement(b));
        let faces = &top.expect("ground").faces;
        let face = faces.iter().find(|f| f.plane.normal.z > 0.9).unwrap();
        (face.material.clone(), face.u_axis, face.v_axis)
    };

    let commands = flat_floor_to_terrain_cmds(&before).expect("commands");
    session.apply(&commands).expect("terrain");
    assert_eq!(ground(session.map()), ground(&before), "same look");
    for p in grid(half) {
        let z = terrain_height(&session, p).expect("terrain");
        assert!(z.abs() < 0.01, "{spec} {p}: {z}");
    }
    let tiles = session.map().blocks.iter();
    let tiles = tiles
        .filter(|b| omni_map::block_has_displacement(b))
        .count();
    assert!((256..=324).contains(&tiles), "{spec}: {tiles} tiles");
    // The road lies on the new ground, and nothing else is wrong with the map either.
    let known: Vec<String> = {
        let mut old = starter(spec);
        old.apply(&[Command::GradeRoadSpline {
            spec: RoadBenchSpec {
                control_points: vec![[-1500.0, 600.0], [1500.0, 600.0]],
                ..RoadBenchSpec::default()
            },
        }])
        .expect("road");
        let findings = old.run_checks().findings;
        findings.into_iter().map(|f| f.code).collect()
    };
    for finding in session.run_checks().findings {
        assert!(known.contains(&finding.code), "{spec}: {finding:?}");
    }
    let again = flat_floor_to_terrain_cmds(session.map()).expect("commands");
    assert!(again.is_empty(), "there is no floor left");
    session.undo().expect("undo");
    assert_eq!(session.map(), &before, "one undo step");
}

#[test]
fn a_huge_floor_stays_below_the_limit_of_terrain_tiles() {
    let session = starter("flat:huge");
    let commands = flat_floor_to_terrain_cmds(session.map()).expect("commands");
    let tiles: usize = commands
        .iter()
        .map(|c| match c {
            Command::StampSubtree { blocks, .. } => blocks.len(),
            _ => 0,
        })
        .sum();
    assert!((900..=1100).contains(&tiles), "{tiles} (engine: 2048)");
}

#[test]
fn a_road_stays_on_the_floor_that_becomes_terrain_beside_a_landscape() {
    let mut session = starter("flat:small");
    let road = RoadBenchSpec {
        control_points: vec![[-3300.0, -1500.0], [-3300.0, 1500.0]],
        ..RoadBenchSpec::default()
    };
    session
        .apply(&[Command::GradeRoadSpline { spec: road }])
        .expect("road");
    session
        .insert_landscape(&landscape(2048.0))
        .expect("landscape");
    assert_road_lies_on_ground(session.map());
    let commands = flat_floor_to_terrain_cmds(session.map()).expect("commands");
    session.apply(&commands).expect("terrain");
    assert_eq!(flat_floor_area(session.map()), None);
    assert_road_lies_on_ground(session.map());
}

/// Every piece of road is bound to the block right below its middle.
fn assert_road_lies_on_ground(map: &omni_session::Map) {
    let mut pieces = 0;
    for piece in map
        .entities
        .iter()
        .filter(|e| e.classname == "info_overlay")
    {
        let at: Vec<f64> = piece.properties["BasisOrigin"]
            .split(' ')
            .map(|v| v.parse().expect("number"))
            .collect();
        let at = DVec2::new(at[0], at[1]) + 0.5;
        let below = map.blocks.iter().find(|b| {
            let ground = omni_map::is_starter_floor_block(b) || omni_map::block_has_displacement(b);
            let bb = b.bounds().unwrap();
            ground && at.cmpge(bb.min.truncate()).all() && at.cmplt(bb.max.truncate()).all()
        });
        let faces = &below.expect("ground").faces;
        let top = faces.iter().find(|f| f.plane.normal.z > 0.9);
        let id = top.and_then(|f| f.vmf_side_id).expect("id").to_string();
        let sides = &piece.properties["sides"];
        assert!(
            sides.split(' ').any(|s| s == id),
            "{sides} at {at}, not {id}"
        );
        pieces += 1;
    }
    assert!(pieces >= 8, "{pieces}");
}
