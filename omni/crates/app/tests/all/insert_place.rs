//! Ready-made things appear where the user looks, on the ground and beside other buildings.

use std::sync::Arc;

use glam::DVec3;
use omni_app::gui::{Lang, SmartPreset, StudioHost, UiAction};
use omni_mcp::LocalSessionBackend;
use omni_session::{ArchShapeParams, Session, StarterOptions, sample_displacement_height_at};
use omni_view::ViewKind;

type Bounds = (DVec3, DVec3);

fn new_blocks(host: &mut StudioHost, action: UiAction) -> Bounds {
    let arc = host.backend().session();
    let undo = arc.lock().unwrap().history().undo_len();
    arc.lock().unwrap().set_selection(Vec::new());
    host.execute_ui_action(action);
    let session = arc.lock().unwrap();
    assert_eq!(session.history().undo_len(), undo + 1, "one undo step");
    let created = session.selection().to_vec();
    let blocks = session.map().blocks.iter();
    let bounds = blocks
        .filter(|b| created.contains(&b.id))
        .filter_map(|b| b.bounds().ok())
        .map(|b| (b.min, b.max));
    bounds
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        .expect("inserted blocks")
}

#[test]
fn huts_and_shapes_stand_on_the_ground_in_view() {
    let options = StarterOptions::parse("highlands:small:noon:3").unwrap();
    let session = Session::new_from_starter(&options).unwrap();
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), Lang::En);
    let ground = |host: &StudioHost, x: f64, y: f64| {
        let arc = host.backend().session();
        let session = arc.lock().unwrap();
        sample_displacement_height_at(&session.map().blocks, x, y, None).expect("terrain")
    };
    let at = DVec3::new(1200.0, -900.0, ground(&host, 1200.0, -900.0));
    host.cameras
        .get_mut(ViewKind::Perspective3D)
        .look_at(at + DVec3::new(-700.0, -700.0, 600.0), at);

    let first = new_blocks(&mut host, UiAction::InsertPreset(SmartPreset::SealedHut));
    let center = (first.0 + first.1) * 0.5;
    assert!(center.truncate().distance(at.truncate()) < 64.0, "{center}");
    assert!(
        (first.0.z - at.z).abs() <= 16.0,
        "{} on {}",
        first.0.z,
        at.z
    );

    // Looking at the hut now, so the next thing goes beside it and not into it.
    let stairs = UiAction::InsertArchShape {
        shape: ArchShapeParams::Stairs {
            width_hu: 128.0,
            length_hu: 256.0,
            height_hu: 128.0,
            step_count: 8,
            auto_player_clip: true,
        },
        yaw_deg: 0.0,
        tie_to_detail: false,
    };
    let second = new_blocks(&mut host, stairs);
    assert!(second.0.x >= first.1.x, "{second:?} beside {first:?}");
    let below = ground(
        &host,
        (second.0.x + second.1.x) * 0.5,
        (second.0.y + second.1.y) * 0.5,
    );
    assert!(
        (second.0.z - below).abs() <= 16.0,
        "{} on {below}",
        second.0.z
    );
}

/// A new starting map is seen as a whole, from outside of its walls.
#[test]
fn nothing_lands_outside_of_the_map() {
    let session = Session::new_empires_starter().unwrap();
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), Lang::En);
    for (eye, target) in [
        (DVec3::new(-9000.0, -7500.0, 4000.0), DVec3::ZERO),
        (
            DVec3::new(-9000.0, 0.0, 500.0),
            DVec3::new(-20_000.0, 0.0, 0.0),
        ),
        (
            DVec3::new(3900.0, 0.0, 300.0),
            DVec3::new(9000.0, 0.0, 300.0),
        ),
    ] {
        host.cameras
            .get_mut(ViewKind::Perspective3D)
            .look_at(eye, target);
        let (min, max) = new_blocks(&mut host, UiAction::InsertPreset(SmartPreset::SealedHut));
        assert!(
            min.min_element() >= -4064.0 && max.max_element() <= 4064.0,
            "{min} {max}"
        );
    }
}
