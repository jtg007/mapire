//! Regression test ensuring switching Atmosphere presets (`AlpineNoon` / `DuskAssault` / etc.)
//! never teleports an existing 3D-skybox `sky_camera` out of its sealed compartment into the void.

use omni_session::{AtmospherePreset, Command, Session, SkyboxRingConfig, StarterOptions};

#[test]
fn apply_atmosphere_preserves_existing_skybox_ring_camera_and_avoids_outside_world_error() {
    let mut sess = Session::new_from_starter(&StarterOptions::default()).expect("starter");
    sess.apply(&[Command::Build3dSkyboxRing {
        config: SkyboxRingConfig::default(),
    }])
    .expect("build 3d skybox ring");

    let before_origin = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .and_then(|e| e.origin())
        .expect("sky_camera after ring build");

    sess.apply_atmosphere_preset(AtmospherePreset::DuskAssault, true, false)
        .expect("apply dusk assault");

    let sky_cam = sess
        .map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .expect("sky_camera still present");
    let after_origin = sky_cam.origin().expect("sky_camera origin");
    assert!(
        (after_origin - before_origin).length() < 1e-6,
        "apply_atmosphere must preserve existing sky_camera origin ({before_origin:?} != {after_origin:?})"
    );
    assert_eq!(
        sky_cam.properties.get("fogcolor").map(String::as_str),
        Some(AtmospherePreset::DuskAssault.spec().fog_color),
        "sky_camera fogcolor must still synchronize with the chosen atmosphere preset"
    );

    let report = sess.run_checks();
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "entity_outside_world"),
        "switching atmosphere must not produce entity_outside_world: {:?}",
        report.findings
    );
}

#[test]
fn asset_streamer_re_requests_skybox_when_switching_a_to_b_and_back_to_a() {
    let mut streamer = omni_session::AssetStreamer::new();
    assert!(streamer.request_skybox("empsky_day"));
    assert!(
        !streamer.request_skybox("empsky_day"),
        "duplicate in-flight request for the same skybox must still deduplicate"
    );
    assert!(streamer.request_skybox("sky_day01_07"));
    assert!(
        streamer.request_skybox("empsky_day"),
        "switching back A -> B -> A must re-request skybox A"
    );
}
