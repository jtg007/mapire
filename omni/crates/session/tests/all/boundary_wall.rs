//! Every new map is closed with an invisible wall, and existing maps get one with a single click.

use omni_map::{has_boundary_wall, is_tall_clip_wall};
use omni_session::{Command, Session, StarterOptions};

fn codes(session: &Session) -> Vec<String> {
    let report = session.run_checks();
    report.findings.into_iter().map(|f| f.code).collect()
}

#[test]
fn wall_can_be_restored_with_one_click_and_one_undo() {
    for spec in ["flat:small", "canyon:small", "islands:small"] {
        let opts = StarterOptions::parse(spec).expect("spec");
        let mut session = Session::new_from_starter(&opts).expect("starter");
        let code = "missing_boundary_wall".to_owned();
        assert!(
            !codes(&session).contains(&code),
            "{spec}: new maps are closed"
        );

        let wall: Vec<Command> = session
            .map()
            .blocks
            .iter()
            .filter(|b| is_tall_clip_wall(b))
            .map(|b| Command::Delete {
                target: b.id.clone(),
            })
            .collect();
        assert!(wall.len() >= 4, "{spec}: {} wall blocks", wall.len());
        session.apply(&wall).expect("remove wall");
        assert!(codes(&session).contains(&code), "{spec}");

        let open = session.map().blocks.len();
        let fixed = session
            .apply_suggested_fixes(Some(std::slice::from_ref(&code)))
            .expect("repair");
        assert_eq!(fixed.applied_codes, std::slice::from_ref(&code), "{spec}");
        assert!(!codes(&session).contains(&code), "{spec}");
        let half = glam::DVec2::splat(opts.span_hu() * 0.5);
        assert!(has_boundary_wall(session.map(), -half, half), "{spec}");

        // Nobody may start or build inside the wall.
        for block in session.map().blocks.iter().filter(|b| is_tall_clip_wall(b)) {
            let b = block.bounds().expect("box");
            for ent in &session.map().entities {
                let Some(p) = ent.origin().filter(|_| {
                    ent.classname.starts_with("emp_") || ent.classname.starts_with("info_player")
                }) else {
                    continue;
                };
                let inside = p.cmpgt(b.min).all() && p.cmplt(b.max).all();
                assert!(!inside, "{spec}: {} stands in the wall", ent.classname);
            }
        }
        session.undo().expect("undo");
        assert_eq!(session.map().blocks.len(), open, "{spec}: one undo step");
    }
}

#[test]
fn dug_holes_do_not_reveal_hidden_ground() {
    let opts = StarterOptions::parse("canyon:small").expect("spec");
    let session = Session::new_from_starter(&opts).expect("starter");
    let code = "hidden_ground_in_hole".to_owned();
    assert!(!codes(&session).contains(&code));
    let mut map = session.map().clone();
    let seal = map
        .blocks
        .iter()
        .position(|b| b.name.as_deref() == Some(omni_map::TERRAIN_SEAL_NAME))
        .expect("seal");
    let b = map.blocks[seal].bounds().expect("box");
    // The same as digging 200 HU deeper than the lowest valley.
    let mut raised = omni_map::Block::from_aabb(
        "tmp",
        b.min,
        b.max.with_z(b.max.z + 200.0),
        "TOOLS/TOOLSNODRAW",
    )
    .expect("box");
    raised.id.clone_from(&map.blocks[seal].id);
    raised.name.clone_from(&map.blocks[seal].name);
    map.blocks[seal] = raised;
    let fix = omni_map::hidden_ground_in_the_way(&map);
    assert_eq!(fix.len(), 1);
    let lowered = fix[0]
        .1
        .as_ref()
        .expect("still seals")
        .bounds()
        .expect("box");
    assert!(lowered.max.z <= b.max.z + 0.1 && lowered.min.z == b.min.z);
}
