//! Every new map has room for the first buildings, and a tight base is repaired with one click.

use omni_session::{Command, SculptBrushKind, SculptStrokeSpec, Session, StarterOptions};

const CODES: [&str; 3] = [
    "base_without_factory_room",
    "base_without_radar_room",
    "base_room_tight",
];

fn starter(spec: &str) -> Session {
    Session::new_from_starter(&StarterOptions::parse(spec).expect("spec")).expect("starter")
}

fn found(session: &Session) -> Vec<String> {
    let findings = session.run_checks().findings;
    let codes = findings.into_iter().map(|f| f.code);
    codes.filter(|c| CODES.contains(&c.as_str())).collect()
}

#[test]
fn new_maps_have_room_in_both_bases() {
    for spec in [
        "flat:small",
        "canyon:small",
        "mesa:medium",
        "highlands:small",
        "islands:small",
    ] {
        assert_eq!(found(&starter(spec)), Vec::<String>::new(), "{spec}");
    }
}

#[test]
fn one_click_makes_room_and_one_undo_takes_it_back() {
    let mut session = starter("canyon:small");
    let vehicle = |s: &Session| {
        let mut all = s.map().entities.iter();
        let found = all.find(|e| e.classname == "emp_imp_commander");
        found.and_then(|e| e.origin()).expect("command vehicle")
    };
    let center = vehicle(&session);
    // Bumps all over the base, except for the middle.
    let samples: Vec<[f64; 3]> = (0..225)
        .map(|i| (f64::from(i % 15 - 7) * 480.0, f64::from(i / 15 - 7) * 480.0))
        .filter(|(x, y)| x.hypot(*y) > 800.0)
        .map(|(x, y)| [center.x + x, center.y + y, center.z])
        .collect();
    let bumps = samples
        .into_iter()
        .map(|sample| Command::SculptDisplacement {
            stroke: SculptStrokeSpec {
                brush: SculptBrushKind::Raise,
                samples: vec![sample],
                radius_hu: 200.0,
                strength_hu: 90.0,
                falloff: 0.5,
                target_z: None,
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            },
            auto_stitch: true,
            reground_entities: true,
        });
    session.apply(&bumps.collect::<Vec<_>>()).expect("bumps");
    let codes = found(&session);
    assert_eq!(codes.len(), 1, "{codes:?}");
    let before = session.map().clone();
    let all = session.apply_suggested_fixes(None).expect("repair all");
    assert!(
        !all.applied_codes.contains(&codes[0]),
        "only when asked for"
    );
    if all.commands_run > 0 {
        session.undo().expect("undo");
    }
    let fixed = session.apply_suggested_fixes(Some(&codes)).expect("repair");
    assert_eq!(fixed.applied_codes, codes);
    assert_eq!(found(&session), Vec::<String>::new());
    session.undo().expect("undo");
    assert_eq!(session.map(), &before, "one undo step");
}
