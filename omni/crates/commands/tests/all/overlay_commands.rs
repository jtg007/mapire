//! `place_overlay`, `edit_overlay` and automatic side binding after moves and copies.

use omni_commands::{Command, EditOverlayCmd, History, PlaceOverlayCmd, SurfaceImageKind};
use omni_map::{Map, OverlayFrame, overlay_side_ids};

fn run(history: &History, json: &str) -> (History, omni_commands::ApplyOutcome) {
    let commands: Vec<Command> = serde_json::from_str(json).expect("command json");
    history.apply(&commands).expect("apply")
}

fn two_platforms() -> History {
    let history = History::new(Map::default());
    run(
        &history,
        r#"[
            {"cmd":"block","name":"low","min":[0,0,0],"max":[512,512,16],"material":"nature/grass"},
            {"cmd":"block","name":"high","min":[1024,0,0],"max":[1536,512,128],"material":"nature/grass"}
        ]"#,
    )
    .0
}

fn sides_of(history: &History, id: &str) -> Vec<u64> {
    let entity = history.map().entities.iter().find(|e| e.id == id);
    overlay_side_ids(entity.expect("entity"))
}

fn side(history: &History, block: &str, face: usize) -> Option<u64> {
    let block = history
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some(block))
        .expect("block");
    block.faces[face].vmf_side_id
}

#[test]
fn placing_binds_assigns_side_ids_and_undoes_in_one_step() {
    let start = two_platforms();
    assert_eq!(side(&start, "low", 5), None);
    let (placed, outcome) = run(
        &start,
        r#"[{"cmd":"place_overlay","material":"overlays\\darkedge","position":[256,256,16],"size":[128,64],"rotation_deg":45}]"#,
    );
    let id = &outcome.created_ids[0];
    let sid = side(&placed, "low", 5).expect("side id assigned");
    assert_eq!(sides_of(&placed, id), vec![sid]);
    let entity = &placed.map().entities[0];
    assert_eq!(entity.properties["material"], "overlays/darkedge");
    let frame = OverlayFrame::from_entity(entity).expect("frame");
    assert!((frame.rotation_deg() - 45.0).abs() < 1e-3);
    let undone = placed.undo().expect("undo");
    assert_eq!(undone.map(), start.map());
}

#[test]
fn moving_an_overlay_binds_it_to_the_new_surface() {
    let (placed, outcome) = run(
        &two_platforms(),
        r#"[{"cmd":"place_overlay","material":"overlays/darkedge","position":[256,256,16]}]"#,
    );
    let id = outcome.created_ids[0].clone();
    let old = sides_of(&placed, &id);

    let (moved, _) = run(
        &placed,
        &format!(r#"[{{"cmd":"move","target":"{id}","delta":[1024,0,112]}}]"#),
    );
    assert_eq!(
        sides_of(&moved, &id),
        vec![side(&moved, "high", 5).expect("bound")]
    );

    // In mid-air nothing fits, so the old binding stays.
    let (floating, _) = run(
        &placed,
        &format!(r#"[{{"cmd":"move","target":"{id}","delta":[0,0,64]}}]"#),
    );
    assert_eq!(sides_of(&floating, &id), old);

    // Moving the brush together with its overlay changes nothing about the binding,
    // no matter in which order the two are listed.
    let (together, _) = run(
        &placed,
        &format!(
            r#"[{{"cmd":"move","target":"{id}","delta":[0,0,64]}},{{"cmd":"move","target":"low","delta":[0,0,64]}}]"#
        ),
    );
    assert_eq!(sides_of(&together, &id), old);
}

#[test]
fn editing_changes_size_rotation_and_material_only_where_possible() {
    let base = two_platforms();
    let place = |kind| {
        Command::PlaceOverlay(Box::new(PlaceOverlayCmd {
            kind,
            material: "decals/blood1".into(),
            position: omni_commands::PositionSpec::Absolute([512.0, 256.0, 8.0]),
            normal: [1.0, 0.0, 0.0],
            size: [64.0, 8.0],
            rotation_deg: 0.0,
        }))
    };
    let (history, outcome) = base
        .apply(&[
            place(SurfaceImageKind::Overlay),
            place(SurfaceImageKind::Decal),
        ])
        .expect("place");
    let [overlay, decal] = [&outcome.created_ids[0], &outcome.created_ids[1]].map(Clone::clone);
    let edit = |target: &str, size, rotation_deg| {
        Command::EditOverlay(Box::new(EditOverlayCmd {
            target: target.to_owned(),
            material: Some("decals/blood2".into()),
            size,
            rotation_deg,
        }))
    };
    let (edited, _) = history
        .apply(&[
            edit(&overlay, Some([32.0, 16.0]), Some(90.0)),
            edit(&decal, None, None),
        ])
        .expect("edit");
    let find = |id: &str| {
        edited
            .map()
            .entities
            .iter()
            .find(|e| e.id == id)
            .expect("entity")
    };
    assert_eq!(find(&overlay).properties["material"], "decals/blood2");
    assert_eq!(find(&decal).properties["texture"], "decals/blood2");
    let size = OverlayFrame::from_entity(find(&overlay))
        .expect("frame")
        .size();
    assert!((size[0] - 32.0).abs() < 1e-3 && (size[1] - 16.0).abs() < 1e-3);
    assert!(
        history
            .apply(&[edit(&decal, Some([8.0, 8.0]), None)])
            .is_err()
    );
    assert!(history.apply(&[edit("low", None, None)]).is_err());
}

#[test]
fn bad_input_is_rejected_with_an_example() {
    let base = two_platforms();
    for json in [
        r#"[{"cmd":"place_overlay","material":"  ","position":[256,256,16]}]"#,
        r#"[{"cmd":"place_overlay","material":"a","position":[256,256,400]}]"#,
        r#"[{"cmd":"place_overlay","material":"a","position":[256,256,16],"size":[0,64]}]"#,
        r#"[{"cmd":"place_overlay","material":"a","position":[256,256,16],"normal":[0,0,0]}]"#,
    ] {
        let commands: Vec<Command> = serde_json::from_str(json).expect("json");
        let error = base.apply(&commands).expect_err("must fail").to_string();
        assert!(error.contains("place_overlay"), "{error}");
    }
}
