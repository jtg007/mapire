//! A whole map can be made larger or smaller, and lifted off the zero point.

use omni_session::{Command, Map, Session, StarterOptions};

fn starter(spec: &str) -> Session {
    let options = StarterOptions::parse(spec).expect("valid starter");
    Session::new_from_starter(&options).expect("starter map")
}

fn resize(session: &mut Session, factor: f64) {
    let lift_hu = 0.0;
    let command = Command::ResizeMap { factor, lift_hu };
    session.apply(&[command]).expect("resize");
}

fn terrain_span(map: &Map) -> f64 {
    let bounds = map
        .blocks
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
        .map(|b| b.bounds().expect("terrain"));
    let (lo, hi) = bounds.fold((f64::MAX, f64::MIN), |(lo, hi), b| {
        (lo.min(b.min.x), hi.max(b.max.x))
    });
    hi - lo
}

/// Height of every tree and rock above the terrain.
fn heights(map: &Map) -> Vec<f64> {
    map.entities
        .iter()
        .filter(|e| e.classname == "prop_static")
        .filter_map(|e| e.origin())
        .step_by(9)
        .filter_map(|p| {
            omni_map::sample_displacement_height_at(&map.blocks, p.x, p.y, None).map(|z| p.z - z)
        })
        .collect()
}

#[test]
fn the_landscape_stretches_and_objects_stay_on_the_ground() {
    let mut session = starter("canyon:medium");
    let before = session.map().clone();
    let commander = |m: &Map, class: &str| {
        let e = m.entities.iter().find(|e| e.classname == class);
        e.and_then(|e| e.origin()).expect("base")
    };
    for factor in [0.75, 1.5] {
        resize(&mut session, factor);
        let map = session.map();
        assert!((terrain_span(map) - terrain_span(&before) * factor).abs() < 1.0);
        assert_eq!(map.entities.len(), before.entities.len());
        for (old, new) in heights(&before).iter().zip(heights(map)) {
            assert!(
                (old - new).abs() < 6.0,
                "{old} HU above ground became {new}"
            );
        }
        // The buildings of a base keep their distance to each other.
        let near = |m: &Map| -> Vec<glam::DVec3> {
            let c = commander(m, "emp_imp_commander");
            let own = m
                .entities
                .iter()
                .filter(|e| e.classname.starts_with("emp_imp"));
            own.filter_map(|e| e.origin()).map(|o| o - c).collect()
        };
        for (old, new) in near(&before).iter().zip(near(map)) {
            assert!(old.distance(new) < 1.0, "{old} became {new}");
        }
        let errors = session.run_checks().error_count();
        assert_eq!(errors, 0, "x{factor}");
        session.undo().expect("undo");
        assert_eq!(session.map(), &before, "one undo step");
    }
    let command = Command::ResizeMap {
        factor: 3.0,
        lift_hu: 0.0,
    };
    let error = session.apply(&[command]).expect_err("too large");
    assert!(error.to_string().contains("Source ends at"), "{error}");
    assert_eq!(session.map(), &before);
}

#[test]
fn houses_keep_their_size() {
    let mut session = starter("flat:medium");
    let room = r#"[{"cmd":"room","name":"hut","origin":[2000,1000,0],"size":[512,384,192]}]"#;
    let commands = omni_session::parse_commands_json(&serde_json::from_str(room).expect("json"));
    session.apply(&commands.expect("room")).expect("room");
    let hut = |s: &Session| {
        let walls = s
            .map()
            .blocks
            .iter()
            .filter(|b| b.name.as_deref().is_some_and(|n| n.starts_with("hut")));
        let all = walls.map(|b| b.bounds().expect("wall"));
        all.reduce(|a, b| omni_map::Aabb {
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        })
        .expect("hut")
    };
    let old = hut(&session);
    resize(&mut session, 0.5);
    let new = hut(&session);
    assert!((old.size() - new.size()).length() < 0.01);
    assert!((old.center().truncate() * 0.5 - new.center().truncate()).length() < 2.0);
    assert!((old.min.z - new.min.z).abs() < 0.01, "still on the floor");
}

#[test]
fn nobody_walks_through_the_zero_point() {
    let code = "ground_at_origin".to_owned();
    let found = |s: &Session| s.run_checks().findings.iter().any(|f| f.code == code);
    for spec in ["canyon:small", "islands:small"] {
        assert!(!found(&starter(spec)), "{spec}");
    }
    let mut session = starter("flat:small");
    // Flat maps start at height 0 like in Hammer, so there the hint offers to lift them.
    assert!(found(&session));
    let all = session.apply_suggested_fixes(None).expect("repair all");
    assert!(!all.applied_codes.contains(&code), "only when asked for");
    let fixed = session.apply_suggested_fixes(Some(std::slice::from_ref(&code)));
    assert_eq!(
        fixed.expect("repair").applied_codes,
        std::slice::from_ref(&code)
    );
    assert!(!found(&session));
    session.undo().expect("undo");
    assert!(found(&session), "one undo step");
}
