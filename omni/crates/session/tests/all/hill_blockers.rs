//! Hills hide what lies behind them: new maps come with hidden blocks inside, and any other map
//! gets them with a single click.

use omni_map::{HILL_CORE_PREFIX, HILL_HINT_NAME, HillState, hidden_ground_in_the_way, hill_state};
use omni_session::{Command, Session, StarterOptions};

fn starter(spec: &str) -> Session {
    Session::new_from_starter(&StarterOptions::parse(spec).expect("spec")).expect("starter")
}

fn is_helper(name: Option<&str>) -> bool {
    name.is_some_and(|n| n.starts_with(HILL_CORE_PREFIX) || n == HILL_HINT_NAME)
}

#[test]
fn new_landscapes_hide_what_lies_behind_hills() {
    for spec in [
        "canyon:medium",
        "mesa:medium",
        "fortress:large",
        "highlands:medium",
    ] {
        let session = starter(spec);
        let map = session.map();
        let (mut cores, mut plane) = (Vec::new(), None);
        for b in map.blocks.iter().filter(|b| is_helper(b.name.as_deref())) {
            let bounds = b.bounds().expect("box");
            if b.name.as_deref() == Some(HILL_HINT_NAME) {
                plane = Some(bounds);
            } else {
                assert!(b.faces.iter().all(|f| f.material == "TOOLS/TOOLSNODRAW"));
                cores.push(bounds);
            }
        }
        let plane = plane.unwrap_or_else(|| panic!("{spec}: no hint plane"));
        assert!(
            (8..=160).contains(&cores.len()),
            "{spec}: {} blocks",
            cores.len()
        );
        // Only blocks that end exactly at the plane close the valleys.
        assert!(
            cores.iter().all(|c| (c.max.z - plane.min.z).abs() < 1e-6),
            "{spec}"
        );
        let sky = map
            .entities
            .iter()
            .filter(|e| e.classname == "func_viscluster");
        let sky: Vec<_> = sky.map(|e| e.blocks[0].bounds().expect("box")).collect();
        assert_eq!(sky.len(), 1, "{spec}");
        assert!((sky[0].min.z - plane.min.z).abs() < 1e-6, "{spec}");
        assert!(
            hidden_ground_in_the_way(map).is_empty(),
            "{spec}: a block sticks out"
        );
        assert_eq!(hill_state(map), HillState::Fine, "{spec}");
        // Bases and resource points stay in the open, and nearly all of them below the plane.
        let (mut places, mut high) = (0, 0);
        for ent in map
            .entities
            .iter()
            .filter(|e| e.classname.starts_with("emp_"))
        {
            let Some(p) = ent
                .origin()
                .filter(|_| !ent.classname.starts_with("emp_info_"))
            else {
                continue;
            };
            places += 1;
            high += usize::from(p.z + 192.0 > plane.min.z);
            let buried = cores
                .iter()
                .any(|c| p.cmpgt(c.min).all() && p.cmplt(c.max).all());
            assert!(!buried, "{spec}: {} inside a hill", ent.classname);
        }
        assert!(
            high * 4 <= places,
            "{spec}: {high} of {places} places above the plane"
        );
    }
}

#[test]
fn hills_of_other_maps_are_filled_with_one_click_and_one_undo() {
    let mut session = starter("canyon:medium");
    let helpers: Vec<Command> = session
        .map()
        .blocks
        .iter()
        .filter(|b| is_helper(b.name.as_deref()))
        .map(|b| b.id.clone())
        .chain(
            session
                .map()
                .entities
                .iter()
                .filter(|e| e.classname == "func_viscluster")
                .map(|e| e.id.clone()),
        )
        .map(|target| Command::Delete { target })
        .collect();
    let count = helpers.len();
    session.apply(&helpers).expect("remove");
    let bare = session.map().blocks.len();
    let code = "hills_without_blocks".to_owned();
    let codes = |s: &Session| -> Vec<String> {
        s.run_checks()
            .findings
            .into_iter()
            .map(|f| f.code)
            .collect()
    };
    assert!(codes(&session).contains(&code));
    let fixed = session
        .apply_suggested_fixes(Some(std::slice::from_ref(&code)))
        .expect("repair");
    assert_eq!(fixed.applied_codes, std::slice::from_ref(&code));
    assert!(!codes(&session).contains(&code));
    let filled = session.map().blocks.len() - bare;
    assert!(filled + 8 >= count, "{filled} of {count} blocks are back");
    assert!(hidden_ground_in_the_way(session.map()).is_empty());
    session.undo().expect("undo");
    assert_eq!(session.map().blocks.len(), bare, "one undo step");
}

#[test]
fn new_hills_are_noticed() {
    let session = starter("canyon:medium");
    let mut map = session.map().clone();
    let mut cores = map.blocks.iter().filter(|b| {
        b.name
            .as_deref()
            .is_some_and(|n| n.starts_with(HILL_CORE_PREFIX))
    });
    let largest = cores.next().expect("core").id.clone();
    map.blocks.retain(|b| b.id != largest);
    // The same as raising a hill where none was before.
    assert_eq!(hill_state(&map), HillState::Outdated);
    let flat = starter("flat:small");
    assert_eq!(hill_state(flat.map()), HillState::Fine, "nothing to hide");
}

#[test]
fn nobody_builds_on_hills_that_no_soldier_can_reach() {
    let session = starter("canyon:large");
    let is_limit = |e: &omni_session::Entity| e.classname == "emp_comm_restrict";
    let zone = session.map().entities.iter().find(|e| is_limit(e));
    let zone: Vec<_> = zone
        .expect("no-build zone")
        .blocks
        .iter()
        .map(|b| b.bounds().expect("box"))
        .collect();
    let span = StarterOptions::parse("canyon:large")
        .expect("spec")
        .span_hu();
    let area: f64 = zone.iter().map(|b| b.size().x * b.size().y).sum();
    let share = area / (span * span);
    assert!(
        (0.3..0.7).contains(&share),
        "{share:.2} of the canyon are hills"
    );
    for ent in session
        .map()
        .entities
        .iter()
        .filter(|e| e.classname.starts_with("emp_"))
    {
        let Some(p) = ent
            .origin()
            .filter(|_| !ent.classname.starts_with("emp_info_map"))
        else {
            continue;
        };
        let inside = zone.iter().any(|z| {
            (p.truncate().cmpgt(z.min.truncate()) & p.truncate().cmplt(z.max.truncate())).all()
        });
        assert!(
            !inside || ent.classname == "emp_info_params",
            "{} on a hill",
            ent.classname
        );
    }

    // The same with one click for a map without limits.
    let mut open = session;
    let id = open
        .map()
        .entities
        .iter()
        .find(|e| is_limit(e))
        .expect("zone")
        .id
        .clone();
    open.apply(&[Command::Delete { target: id }])
        .expect("remove");
    let code = "hills_without_limits".to_owned();
    let found = |s: &Session| s.run_checks().findings.iter().any(|f| f.code == code);
    assert!(found(&open));
    let fixed = open
        .apply_suggested_fixes(Some(std::slice::from_ref(&code)))
        .expect("repair");
    assert_eq!(fixed.applied_codes, std::slice::from_ref(&code));
    assert!(!found(&open));
    open.undo().expect("undo");
    assert!(found(&open), "one undo step");
    // Everybody can walk up these hills, so they stay free.
    let highlands = starter("highlands:medium");
    assert!(!highlands.map().entities.iter().any(is_limit));
}

#[test]
fn digging_into_a_hill_leaves_no_invisible_block_in_the_hole() {
    for spec in ["mesa:small", "highlands:medium"] {
        let mut session = starter(spec);
        let before = session.map().clone();
        let cores = |map: &omni_session::Map| -> Vec<omni_map::Aabb> {
            map.blocks
                .iter()
                .filter(|b| {
                    b.name
                        .as_deref()
                        .is_some_and(|n| n.starts_with(HILL_CORE_PREFIX))
                })
                .map(|b| b.bounds().expect("box"))
                .collect()
        };
        let area = |cores: &[omni_map::Aabb]| -> f64 {
            cores.iter().map(|c| c.size().x * c.size().y).sum()
        };
        let old = cores(&before);
        let big = old
            .iter()
            .max_by(|a, b| (a.size().x * a.size().y).total_cmp(&(b.size().x * b.size().y)))
            .expect("core");
        // A pit at one corner of the largest block, deep below its upper side.
        let dig = Command::SculptDisplacement {
            stroke: omni_session::SculptStrokeSpec {
                brush: omni_session::SculptBrushKind::Flatten,
                samples: vec![[big.min.x + 64.0, big.min.y + 64.0, 0.0]],
                radius_hu: 320.0,
                strength_hu: 4096.0,
                falloff: 0.3,
                target_z: Some(big.max.z - 200.0),
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            },
            auto_stitch: true,
            reground_entities: true,
        };
        session.apply(&[dig]).expect("dig");
        let map = session.map();
        assert!(hidden_ground_in_the_way(map).is_empty(), "{spec}");
        let new = cores(map);
        assert!(
            new.iter().all(|c| c.max.z == big.max.z),
            "{spec}: one height"
        );
        assert!(area(&new) < area(&old), "{spec}: nothing was dug");
        assert!(
            area(&new) > area(&old) - 1536.0 * 1536.0,
            "{spec}: the rest of the hill stays filled"
        );
        let mut names: Vec<_> = map
            .blocks
            .iter()
            .filter_map(|b| b.name.as_deref())
            .collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "{spec}: every name once");
        assert_ne!(hill_state(map), HillState::Empty, "{spec}");
        session.undo().expect("undo");
        assert_eq!(session.map(), &before, "{spec}: one undo step");
    }
}
