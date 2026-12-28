//! The river tool on flat starting maps, and the colours of the valleys that it digs.

use glam::{DVec2, DVec3};
use omni_app::gui::plant_brush::{build_river_commands, build_river_step};
use omni_session::{
    BlockSpec, Command, DEFAULT_WATER_MATERIAL, Map, PositionSpec, RoadBenchSpec, Session,
    StarterOptions, block_has_displacement, sample_displacement_height_at,
};

fn starter(spec: &str) -> Session {
    Session::new_from_starter(&StarterOptions::parse(spec).unwrap()).unwrap()
}

fn line(map: &Map, from: DVec2, to: DVec2) -> Vec<DVec3> {
    (0..=10)
        .map(|i| from.lerp(to, f64::from(i) / 10.0))
        .map(|p| {
            let z = sample_displacement_height_at(&map.blocks, p.x, p.y, None);
            p.extend(z.unwrap_or(0.0))
        })
        .collect()
}

#[test]
fn a_river_can_be_drawn_on_a_flat_map() {
    let mut session = starter("flat:small");
    let road = RoadBenchSpec {
        control_points: vec![[-2500.0, -900.0], [2500.0, -900.0]],
        ..RoadBenchSpec::default()
    };
    session
        .apply(&[Command::GradeRoadSpline { spec: road }])
        .expect("road");
    let before = session.map().clone();
    let (from, to) = (DVec2::new(-1500.0, 200.0), DVec2::new(1500.0, 900.0));
    let river = line(&before, from, to);
    let (commands, water_z) =
        build_river_step(&session, &river, 560.0, 36.0, DEFAULT_WATER_MATERIAL).expect("river");
    session.apply(&commands).expect("apply");

    let height = |p: DVec2| {
        sample_displacement_height_at(&session.map().blocks, p.x, p.y, None).expect("ground")
    };
    for t in [0.1, 0.3, 0.5, 0.7, 0.9] {
        let p = from.lerp(to, t);
        assert!(height(p) < water_z - 24.0, "a bed below the water at {p}");
    }
    // The map stays flat beside the river, and the square water block does not show.
    let across = DVec2::new(-(to - from).y, (to - from).x).normalize();
    for t in [-0.1, 0.0, 0.2, 0.5, 0.8, 1.0, 1.1] {
        for side in [-1.0, 1.0] {
            let p = from.lerp(to, t) + across * side * 640.0;
            assert!(height(p).abs() < 1.0, "{} at {p}", height(p));
        }
    }
    let codes: Vec<String> = session
        .run_checks()
        .findings
        .into_iter()
        .map(|f| f.code)
        .collect();
    let mut old = starter("flat:small");
    old.apply(&[Command::GradeRoadSpline {
        spec: RoadBenchSpec {
            control_points: vec![[-2500.0, -900.0], [2500.0, -900.0]],
            ..RoadBenchSpec::default()
        },
    }])
    .expect("road");
    let old = old.run_checks().findings;
    for code in codes {
        assert!(old.iter().any(|f| f.code == code), "{code}");
    }

    // The road still lies on the ground below it.
    let map = session.map();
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
            let bb = b.bounds().unwrap();
            block_has_displacement(b)
                && at.cmpge(bb.min.truncate()).all()
                && at.cmplt(bb.max.truncate()).all()
        });
        let faces = &below.expect("tile").faces;
        let ground = faces.iter().find(|f| f.displacement.is_some());
        let id = ground.and_then(|f| f.vmf_side_id).expect("id").to_string();
        let sides = &piece.properties["sides"];
        assert!(sides.split(' ').any(|s| s == id), "{sides} at {at}");
        pieces += 1;
    }
    assert!(pieces >= 8, "{pieces}");

    // A second river finds the ground as terrain.
    let (from, to) = (DVec2::new(-1500.0, -2200.0), DVec2::new(1500.0, -1900.0));
    let river = line(session.map(), from, to);
    let step = build_river_step(&session, &river, 560.0, 36.0, DEFAULT_WATER_MATERIAL);
    session.apply(&step.expect("river").0).expect("apply");
    session.undo().expect("undo");
    session.undo().expect("undo");
    assert_eq!(session.map(), &before, "one undo step for each river");
}

#[test]
fn the_river_tool_says_why_nothing_happens() {
    let mut session = Session::new_in_memory();
    let ground = Command::Block {
        name: None,
        shape: BlockSpec::Bounds {
            min: PositionSpec::absolute(-2048.0, -2048.0, -64.0),
            max: PositionSpec::absolute(2048.0, 2048.0, 0.0),
            material: Some("NATURE/GRASSFLOOR001A".to_owned()),
        },
    };
    session.apply(&[ground]).unwrap();
    let river = |to: f64| {
        let ends = [DVec3::ZERO, DVec3::new(to, 0.0, 0.0)];
        build_river_step(&session, &ends, 560.0, 36.0, DEFAULT_WATER_MATERIAL).unwrap_err()
    };
    let (long, short) = (river(1500.0), river(40.0));
    assert!(
        long.0.contains("Block in Gelände umwandeln") && long.1.contains("Turn Block into Terrain")
    );
    assert!(short.0.contains("zu kurz") && short.1.contains("too short"));
}

#[test]
fn a_river_valley_has_the_colours_of_its_landscape() {
    let (from, to) = (DVec2::new(-2600.0, 400.0), DVec2::new(-600.0, -1600.0));
    let mut session = starter("mesa:small");
    let river = line(session.map(), from, to);
    let (commands, water_z) =
        build_river_commands(session.map(), &river, 560.0, 36.0, DEFAULT_WATER_MATERIAL)
            .expect("river");
    session.apply(&commands).expect("apply");

    let dir = (to - from).normalize();
    let (mut steep, mut rock) = (0, 0);
    for block in session
        .map()
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
    {
        let shape = block.reconstruct().unwrap();
        for face in &shape.faces {
            let src = &block.faces[face.face_index];
            let Some(grid) = &src.displacement else {
                continue;
            };
            let (points, _) = grid
                .eval_world_positions(&face.vertices, face.normal_out)
                .unwrap();
            for (r, c) in (1..8).flat_map(|r| (1..8).map(move |c| (r, c))) {
                let p = points[r * 9 + c];
                let along = (p.truncate() - from).dot(dir);
                let side = (p.truncate() - from).perp_dot(dir).abs();
                if along < 200.0 || along > from.distance(to) - 200.0 || side > 420.0 {
                    continue;
                }
                let x = points[r * 9 + c + 1] - points[r * 9 + c - 1];
                let y = points[(r + 1) * 9 + c] - points[(r - 1) * 9 + c];
                let slope = x.cross(y).normalize().z.abs().acos().to_degrees();
                if slope > 50.0 && p.z > water_z + 60.0 {
                    steep += 1;
                    let shows = src.material.contains("_rock_");
                    rock += usize::from(shows && grid.alphas[r * 9 + c] > 200.0);
                }
            }
        }
    }
    assert!(steep > 40, "the river cuts through a hill ({steep})");
    assert!(rock * 10 >= steep * 9, "rock on {rock} of {steep}");
}
