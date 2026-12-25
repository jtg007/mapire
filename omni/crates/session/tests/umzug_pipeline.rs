use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec2;
use omni_session::{
    AtmospherePreset, ErosionConfig, RoadSpline, ScatterConfig, Session, TerrainGenConfig,
    analyze_bsp_budget, bump_map_version, pack_files_into_bsp_bytes,
};

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = env::temp_dir().join(format!("omni_umzug_test_{label}_{pid}_{id}"));
    if dir.exists() {
        let _ = fs::remove_dir_all(&dir);
    }
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn empires_starter_atmosphere_terrain_overview_guardian_and_real_vbsp() {
    let tmp = temp_dir("full_pipeline");
    let vmf_path = tmp.join("emp_alpine_test_a1.vmf");

    let mut session = Session::new_empires_starter().expect("create empires starter");
    let initial_blocks = session.map().blocks.len();

    // Raum 7: apply AlpineNoon atmosphere + watertight 3D skybox + sky_camera + cubemaps.
    session
        .apply_atmosphere_preset(AtmospherePreset::AlpineNoon, true, true)
        .expect("apply atmosphere preset");

    let fog = session
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .expect("env_fog_controller");
    let sky_cam = session
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "sky_camera")
        .expect("sky_camera");
    // Hard Source Engine Rule: sky_camera carries exact UNDIVIDED fogstart/fogend.
    assert_eq!(
        fog.properties.get("fogstart"),
        sky_cam.properties.get("fogstart")
    );
    assert_eq!(
        fog.properties.get("fogend"),
        sky_cam.properties.get("fogend")
    );

    // Raum 5 & 6: generate eroded Power-3 displacements + nodraw sealers + vehicle road + props
    // cleanly inside the starter map's sealed footprint.
    let hf_cfg = TerrainGenConfig {
        width: 33,
        height: 33,
        world_min: DVec2::new(-1024.0, -1024.0),
        world_max: DVec2::new(1024.0, 1024.0),
        base_z: -48.0,
        amplitude_hu: 36.0,
        frequency: 2.0,
        octaves: 3,
        ridge_weight: 0.35,
        seed: 77,
    };
    let erosion = ErosionConfig {
        seed: 77,
        droplets: 200,
        thermal_iterations: 4,
        ..ErosionConfig::default()
    };
    let road = RoadSpline::new(vec![
        DVec2::new(-900.0, 0.0),
        DVec2::new(-300.0, 48.0),
        DVec2::new(300.0, -48.0),
        DVec2::new(900.0, 0.0),
    ]);
    let scatter = ScatterConfig {
        seed: 77,
        spacing_hu: 384.0,
        road_margin_hu: 128.0,
        max_props: 12,
        ..ScatterConfig::default()
    };

    let (blocks_added, props_added) = session
        .add_terrain_layer(&hf_cfg, &erosion, &[road], Some(&scatter))
        .expect("add terrain layer");
    assert!(
        blocks_added >= 8,
        "expected displacement + nodraw sealer blocks"
    );
    assert!(props_added > 0, "expected terrain-snapped props");
    assert!(
        session
            .map()
            .blocks
            .iter()
            .any(|b| b.faces.iter().any(|f| f.displacement.is_some())),
        "expected Power-3 displacement faces"
    );

    // Raum 8: update minimap overview + verify resource descriptor and version bump.
    let (overview, overview_txt) = session
        .update_minimap_overview("emp_alpine_test_a1")
        .expect("update minimap overview");
    assert_eq!(overview.map_name, "emp_alpine_test_a1");
    assert!(overview_txt.contains("\"maps/emp_alpine_test_a1\""));
    assert_eq!(bump_map_version("emp_alpine_test_a1"), "emp_alpine_test_a2");
    assert_eq!(bump_map_version("emp_alpine_test"), "emp_alpine_test_a1");

    // Raum 4: Empires guardian passes with ZERO errors!
    let report = session.run_checks();
    assert_eq!(
        report.error_count(),
        0,
        "unexpected guardian errors: {:#?}",
        report.findings
    );

    // Export VMF and compile through real VBSP on Linux!
    session.export_vmf(&vmf_path).expect("export terrain VMF");
    let vmf_text = fs::read_to_string(&vmf_path).expect("read exported VMF");
    assert!(vmf_text.contains("dispinfo"));
    assert!(vmf_text.contains("\"power\" \"3\""));

    #[cfg(not(windows))]
    {
        let vbsp = Session::check_vmf_seal(&vmf_path, None).expect("run real VBSP on terrain VMF");
        assert!(
            vbsp.success && !vbsp.leaked,
            "terrain + displacements + 3D skybox failed real VBSP: {vbsp:?}"
        );
    }

    // Undo cleanly reverts overview -> terrain -> atmosphere.
    session.undo().expect("undo overview");
    session.undo().expect("undo terrain");
    assert!(
        session.map().blocks.len() == initial_blocks + 6,
        "undoing terrain should leave starter + 6 sky3d shell blocks"
    );
    session.undo().expect("undo atmosphere");
    assert_eq!(session.map().blocks.len(), initial_blocks);

    // Verify BSP budget & pakfile helpers are cleanly re-exported from omni-session.
    assert!(analyze_bsp_budget(b"not a bsp").is_err());
    assert!(pack_files_into_bsp_bytes(b"not a bsp", &[]).is_err());

    let _ = fs::remove_dir_all(&tmp);
}
