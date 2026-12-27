use glam::DVec3;
use omni_map::{Entity, Map};

use crate::{
    ApplyOutcome, Command, CommandError, History, PortalPairSpec, SkyboxSyncSpec,
    canonical_map_hash, is_valid_empires_chassis,
};

fn check_roundtrip_undo_redo(h0: &History, cmd: &Command) -> (History, ApplyOutcome) {
    let hash0 = canonical_map_hash(h0.map());
    let encoded = serde_json::to_string(cmd).unwrap();
    let decoded: Command = serde_json::from_str(&encoded).unwrap();
    assert_eq!(&decoded, cmd);
    let (h1, out) = h0.apply(&[decoded]).unwrap();
    let hash1 = canonical_map_hash(h1.map());
    let undone = h1.undo().unwrap();
    assert_eq!(canonical_map_hash(undone.map()), hash0);
    assert_eq!(canonical_map_hash(undone.redo().unwrap().map()), hash1);
    (h1, out)
}

fn find_by_name<'a>(map: &'a Map, name: &str) -> &'a Entity {
    map.entities
        .iter()
        .find(|e| e.name.as_deref() == Some(name))
        .unwrap_or_else(|| panic!("missing entity named `{name}`"))
}

#[test]
fn skybox_sync_serde_determinism_undo_redo_and_undivided_fog() {
    let mut map = Map::new();
    map.entities.push(
        Entity::point("e_fog", "env_fog_controller")
            .with_property("origin", "0 0 128")
            .with_property("fogenable", "1")
            .with_property("spawnflags", "1")
            .with_property("farz", "65536")
            .with_property("fogstart", "3200")
            .with_property("fogend", "18400")
            .with_property("fogcolor", "120 150 200")
            .with_property("fogmaxdensity", "0.9"),
    );

    let json = r#"{
        "cmd": "setup_skybox_sync",
        "name": "sky_orrery",
        "measure_target": "world_beam_rig",
        "measure_reference": [0, 0, 256],
        "target": "sky_beam_rig",
        "target_reference": [0, 0, -4096]
    }"#;
    let cmd: Command = serde_json::from_str(json).unwrap();
    assert!(matches!(cmd, Command::SetupSkyboxSync(_)));

    let h0_a = History::new(map.clone());
    let h0_b = History::new(map);
    let (h1_a, out_a) = check_roundtrip_undo_redo(&h0_a, &cmd);
    let (h1_b, out_b) = check_roundtrip_undo_redo(&h0_b, &cmd);

    assert_eq!(
        canonical_map_hash(h1_a.map()),
        canonical_map_hash(h1_b.map())
    );
    assert_eq!(out_a, out_b);
    assert!(out_a.modified_ids.is_empty());
    // Created: world_ref, sky_ref, logic_measure_movement, sky_camera
    assert_eq!(out_a.created_ids.len(), 4);

    let mover = find_by_name(h1_a.map(), "sky_orrery");
    assert_eq!(mover.classname, "logic_measure_movement");
    assert_eq!(
        mover.properties.get("MeasureTarget").map(String::as_str),
        Some("world_beam_rig")
    );
    assert_eq!(
        mover.properties.get("MeasureReference").map(String::as_str),
        Some("sky_orrery_world_ref")
    );
    assert_eq!(
        mover.properties.get("Target").map(String::as_str),
        Some("sky_beam_rig")
    );
    assert_eq!(
        mover.properties.get("TargetReference").map(String::as_str),
        Some("sky_orrery_sky_ref")
    );
    assert_eq!(
        mover.properties.get("TargetScale").map(String::as_str),
        Some("0.0625")
    );
    assert_eq!(
        mover.properties.get("MeasureType").map(String::as_str),
        Some("0")
    );
    assert_eq!(mover.origin(), Some(DVec3::new(0.0, 0.0, -4096.0)));

    let wref = find_by_name(h1_a.map(), "sky_orrery_world_ref");
    assert_eq!(wref.classname, "info_target");
    assert_eq!(wref.origin(), Some(DVec3::new(0.0, 0.0, 256.0)));
    let sref = find_by_name(h1_a.map(), "sky_orrery_sky_ref");
    assert_eq!(sref.classname, "info_target");
    assert_eq!(sref.origin(), Some(DVec3::new(0.0, 0.0, -4096.0)));

    // Hard Source Engine Rule: sky_camera MUST carry exact UNDIVIDED 1:1 fog values (never / 16).
    let cam = h1_a
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "sky_camera")
        .unwrap();
    assert_eq!(cam.properties.get("scale").map(String::as_str), Some("16"));
    assert_eq!(
        cam.properties.get("fogenable").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        cam.properties.get("fogstart").map(String::as_str),
        Some("3200")
    );
    assert_eq!(
        cam.properties.get("fogend").map(String::as_str),
        Some("18400")
    );
    assert_eq!(
        cam.properties.get("fogcolor").map(String::as_str),
        Some("120 150 200")
    );
    assert_eq!(cam.origin(), Some(DVec3::new(0.0, 0.0, -4096.0)));
}

#[test]
fn skybox_sync_repairs_existing_sky_camera_and_unsafe_fog_and_respects_opt_out() {
    let mut map = Map::new();
    map.entities.push(
        Entity::point("e_fog", "env_fog_controller")
            .with_property("origin", "0 0 64")
            .with_property("fogenable", "0")
            .with_property("spawnflags", "0")
            .with_property("farz", "-1")
            .with_property("fogstart", "4096")
            .with_property("fogend", "20480")
            .with_property("fogcolor", "200 180 160"),
    );
    map.entities.push(
        Entity::point("e_skycam", "sky_camera")
            .with_property("origin", "0 0 -4096")
            .with_property("scale", "16")
            .with_property("fogenable", "0")
            .with_property("fogstart", "256")
            .with_property("fogend", "1280"),
    );

    let cmd = Command::SetupSkyboxSync(Box::new(SkyboxSyncSpec {
        name: "sky_crane".to_owned(),
        measure_target: "crane_world".to_owned(),
        measure_reference: [100.0, 200.0, 0.0],
        target: "crane_sky".to_owned(),
        target_reference: [0.0, 0.0, -4096.0],
        scale: Some(0.125),
        measure_type: Some(1),
        ensure_sky_camera: Some(true),
    }));
    let (h1, out) = check_roundtrip_undo_redo(&History::new(map), &cmd);
    assert!(out.modified_ids.contains(&"e_fog".to_owned()));
    assert!(out.modified_ids.contains(&"e_skycam".to_owned()));

    let fog = h1.map().entities.iter().find(|e| e.id == "e_fog").unwrap();
    assert_eq!(
        fog.properties.get("fogenable").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        fog.properties.get("spawnflags").map(String::as_str),
        Some("1")
    );
    let farz: f64 = fog.properties.get("farz").unwrap().parse().unwrap();
    assert!(farz >= 49_152.0);

    let cam = h1
        .map()
        .entities
        .iter()
        .find(|e| e.id == "e_skycam")
        .unwrap();
    assert_eq!(
        cam.properties.get("fogstart").map(String::as_str),
        Some("4096")
    );
    assert_eq!(
        cam.properties.get("fogend").map(String::as_str),
        Some("20480")
    );
    assert_eq!(
        cam.properties.get("fogcolor").map(String::as_str),
        Some("200 180 160")
    );
    assert_eq!(
        cam.properties.get("fogenable").map(String::as_str),
        Some("1")
    );

    // Opt-out ensure_sky_camera leaves map with zero sky_camera / env_fog_controller.
    let no_cam_cmd = Command::SetupSkyboxSync(Box::new(SkyboxSyncSpec {
        name: "sky_only_mover".to_owned(),
        measure_target: "m_src".to_owned(),
        measure_reference: [0.0, 0.0, 0.0],
        target: "m_dst".to_owned(),
        target_reference: [0.0, 0.0, -2048.0],
        scale: None,
        measure_type: None,
        ensure_sky_camera: Some(false),
    }));
    let (h_nc, out_nc) = check_roundtrip_undo_redo(&History::new(Map::new()), &no_cam_cmd);
    assert_eq!(out_nc.created_ids.len(), 3);
    assert!(
        !h_nc
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "sky_camera")
    );
    assert!(
        !h_nc
            .map()
            .entities
            .iter()
            .any(|e| e.classname == "env_fog_controller")
    );
}

#[test]
fn skybox_sync_validation_rejects_bad_inputs_atomically() {
    let h0 = History::new(Map::new());
    let base = SkyboxSyncSpec {
        name: "sky_sync".to_owned(),
        measure_target: "a".to_owned(),
        measure_reference: [0.0, 0.0, 0.0],
        target: "b".to_owned(),
        target_reference: [0.0, 0.0, -4096.0],
        scale: Some(0.0625),
        measure_type: Some(0),
        ensure_sky_camera: Some(true),
    };

    for bad_scale in [0.0, -0.0625, f64::NAN, f64::INFINITY] {
        let mut s = base.clone();
        s.scale = Some(bad_scale);
        assert!(matches!(
            h0.apply(&[Command::SetupSkyboxSync(Box::new(s))]),
            Err(CommandError::InvalidArgument {
                command: "setup_skybox_sync",
                ..
            })
        ));
    }

    let mut bad_type = base.clone();
    bad_type.measure_type = Some(2);
    assert!(matches!(
        h0.apply(&[Command::SetupSkyboxSync(Box::new(bad_type))]),
        Err(CommandError::InvalidArgument {
            command: "setup_skybox_sync",
            ..
        })
    ));

    let mut bad_ref = base;
    bad_ref.measure_reference = [f64::NAN, 0.0, 0.0];
    assert!(matches!(
        h0.apply(&[Command::SetupSkyboxSync(Box::new(bad_ref))]),
        Err(CommandError::InvalidArgument {
            command: "setup_skybox_sync",
            ..
        })
    ));
}

#[test]
fn portal_pair_one_way_cross_wiring_aprons_and_determinism() {
    let json = r#"{
        "cmd": "setup_portal_pair",
        "name": "rift_north",
        "side_a": [0, 0, 128],
        "side_b": [4096, 0, 128],
        "yaw_a": 0,
        "yaw_b": 180
    }"#;
    let cmd: Command = serde_json::from_str(json).unwrap();

    let (h1_a, out_a) = check_roundtrip_undo_redo(&History::new(Map::new()), &cmd);
    let (h1_b, out_b) = check_roundtrip_undo_redo(&History::new(Map::new()), &cmd);
    assert_eq!(
        canonical_map_hash(h1_a.map()),
        canonical_map_hash(h1_b.map())
    );
    assert_eq!(out_a, out_b);

    // 4 trigger_portal + 2 info_target landmarks + 4 exit apron restrict brushes = 10 entities.
    assert_eq!(out_a.created_ids.len(), 10);

    let a_out = find_by_name(h1_a.map(), "rift_north_a_out");
    let b_in = find_by_name(h1_a.map(), "rift_north_b_in");
    let b_out = find_by_name(h1_a.map(), "rift_north_b_out");
    let a_in = find_by_name(h1_a.map(), "rift_north_a_in");

    assert_eq!(a_out.classname, "trigger_portal");
    assert_eq!(
        a_out.properties.get("RemotePortal").map(String::as_str),
        Some("rift_north_b_in")
    );
    assert_eq!(
        a_out.properties.get("StartDisabled").map(String::as_str),
        Some("0")
    );
    assert_eq!(
        b_out.properties.get("RemotePortal").map(String::as_str),
        Some("rift_north_a_in")
    );
    assert_eq!(
        b_out.properties.get("StartDisabled").map(String::as_str),
        Some("0")
    );

    // Exit receivers are strictly 1-way (no RemotePortal back-link, StartDisabled = 1).
    assert!(!a_in.properties.contains_key("RemotePortal"));
    assert!(!b_in.properties.contains_key("RemotePortal"));
    assert_eq!(
        a_in.properties.get("StartDisabled").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        b_in.properties.get("StartDisabled").map(String::as_str),
        Some("1")
    );

    // Verify Heavy-Tank clearance [64, 384, 256] and 512 HU lane separation.
    for portal in [a_out, b_in, b_out, a_in] {
        assert_eq!(portal.blocks.len(), 1);
        assert!(
            portal.blocks[0]
                .faces
                .iter()
                .all(|f| f.material == "TOOLS/TOOLSTRIGGER")
        );
        let bb = portal.blocks[0].bounds().unwrap();
        let sz = bb.max - bb.min;
        assert!((sz.x - 64.0).abs() < 1e-6);
        assert!((sz.y - 384.0).abs() < 1e-6);
        assert!((sz.z - 256.0).abs() < 1e-6);
    }
    let dist_a = a_out.origin().unwrap().distance(a_in.origin().unwrap());
    let dist_b = b_out.origin().unwrap().distance(b_in.origin().unwrap());
    assert!((dist_a - 512.0).abs() < 1e-6);
    assert!((dist_b - 512.0).abs() < 1e-6);

    // Verify both 512 HU exit aprons have emp_mine_restrict + emp_comm_restrict with NODRAW.
    for (nm, cls) in [
        ("rift_north_a_apron_mine_restrict", "emp_mine_restrict"),
        ("rift_north_a_apron_comm_restrict", "emp_comm_restrict"),
        ("rift_north_b_apron_mine_restrict", "emp_mine_restrict"),
        ("rift_north_b_apron_comm_restrict", "emp_comm_restrict"),
    ] {
        let ent = find_by_name(h1_a.map(), nm);
        assert_eq!(ent.classname, cls);
        assert!(
            ent.blocks[0]
                .faces
                .iter()
                .all(|f| f.material == "TOOLS/TOOLSNODRAW")
        );
        let bb = ent.blocks[0].bounds().unwrap();
        assert!((bb.max.x - bb.min.x - 512.0).abs() < 1e-6);
    }
}

#[test]
fn portal_pair_chassis_filters_single_multi_chained_and_rejection() {
    assert!(is_valid_empires_chassis("NF Aty Tank"));
    assert!(!is_valid_empires_chassis("NF Arty Tank"));

    // 1) Single chassis ("NF Aty Tank") -> 1 filter entity, no filter_multi.
    let single_cmd = Command::SetupPortalPair(Box::new(PortalPairSpec {
        name: "arty_gate".to_owned(),
        side_a: [0.0, 0.0, 128.0],
        side_b: [2048.0, 0.0, 128.0],
        yaw_a: 45.0,
        yaw_b: 225.0,
        opening_size: None,
        lane_offset_hu: None,
        chassis_filter: Some(vec!["NF Aty Tank".to_owned()]),
        exit_apron_restrict: Some(false),
        low_g_cushion_b: Some(false),
    }));
    let (h1, _) = check_roundtrip_undo_redo(&History::new(Map::new()), &single_cmd);
    let f0 = find_by_name(h1.map(), "arty_gate_filter_0");
    assert_eq!(f0.classname, "emp_filter_activator_chassisname");
    assert_eq!(
        f0.properties.get("filterchassisname").map(String::as_str),
        Some("NF Aty Tank")
    );
    assert!(
        !h1.map()
            .entities
            .iter()
            .any(|e| e.classname == "filter_multi")
    );
    assert_eq!(
        find_by_name(h1.map(), "arty_gate_a_out")
            .properties
            .get("filtername")
            .map(String::as_str),
        Some("arty_gate_filter_0")
    );
    assert_eq!(
        find_by_name(h1.map(), "arty_gate_b_out")
            .properties
            .get("filtername")
            .map(String::as_str),
        Some("arty_gate_filter_0")
    );
    // Non-axial rotated brushes validate cleanly.
    for e in &h1.map().entities {
        for blk in &e.blocks {
            blk.validate().unwrap();
        }
    }

    // 2) 6 chassis -> 6 leaf filters + 2 chained filter_multi (OR, <= 5 slots each).
    let six_cmd = Command::SetupPortalPair(Box::new(PortalPairSpec {
        name: "light_express".to_owned(),
        side_a: [0.0, 0.0, 128.0],
        side_b: [3072.0, 1024.0, 128.0],
        yaw_a: 0.0,
        yaw_b: 90.0,
        opening_size: None,
        lane_offset_hu: None,
        chassis_filter: Some(vec![
            "NF Jeep".to_owned(),
            "Imperial Jeep".to_owned(),
            "NF APC".to_owned(),
            "Imperial APC".to_owned(),
            "NF Light Tank".to_owned(),
            "Imperial AFV".to_owned(),
        ]),
        exit_apron_restrict: Some(false),
        low_g_cushion_b: Some(false),
    }));
    let (h2, _) = check_roundtrip_undo_redo(&History::new(Map::new()), &six_cmd);
    let root_multi = find_by_name(h2.map(), "light_express_filter");
    assert_eq!(root_multi.classname, "filter_multi");
    assert_eq!(
        root_multi.properties.get("filtertype").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        root_multi.properties.get("Filter05").map(String::as_str),
        Some("light_express_filter_multi_2")
    );
    let chain_multi = find_by_name(h2.map(), "light_express_filter_multi_2");
    assert_eq!(chain_multi.classname, "filter_multi");
    assert_eq!(
        chain_multi.properties.get("Filter01").map(String::as_str),
        Some("light_express_filter_4")
    );
    assert_eq!(
        chain_multi.properties.get("Filter02").map(String::as_str),
        Some("light_express_filter_5")
    );
    assert_eq!(
        find_by_name(h2.map(), "light_express_a_out")
            .properties
            .get("filtername")
            .map(String::as_str),
        Some("light_express_filter")
    );

    // 3) Invalid chassis ("NF Arty Tank" typo) rejected cleanly with hint.
    let bad_cmd = Command::SetupPortalPair(Box::new(PortalPairSpec {
        name: "bad_gate".to_owned(),
        side_a: [0.0, 0.0, 128.0],
        side_b: [2048.0, 0.0, 128.0],
        yaw_a: 0.0,
        yaw_b: 180.0,
        opening_size: None,
        lane_offset_hu: None,
        chassis_filter: Some(vec!["NF Arty Tank".to_owned()]),
        exit_apron_restrict: Some(false),
        low_g_cushion_b: Some(false),
    }));
    let err = History::new(Map::new()).apply(&[bad_cmd]).unwrap_err();
    match err {
        CommandError::InvalidArgument {
            command: "setup_portal_pair",
            message,
            ..
        } => assert!(message.contains("NF Aty Tank"), "got: {message}"),
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn portal_pair_low_g_cushion_b_geometry_and_keyvalues() {
    let cmd = Command::SetupPortalPair(Box::new(PortalPairSpec {
        name: "orbital_drop".to_owned(),
        side_a: [0.0, 0.0, 128.0],
        side_b: [0.0, 4096.0, 1024.0],
        yaw_a: 90.0,
        yaw_b: 270.0,
        opening_size: None,
        lane_offset_hu: Some(640.0),
        chassis_filter: None,
        exit_apron_restrict: Some(true),
        low_g_cushion_b: Some(true),
    }));
    let (h1, out) = check_roundtrip_undo_redo(&History::new(Map::new()), &cmd);
    // 4 portals + 2 landmarks + 4 aprons + 2 cushion triggers = 12 entities.
    assert_eq!(out.created_ids.len(), 12);

    let b_in = find_by_name(h1.map(), "orbital_drop_b_in");
    let b_in_bb = b_in.blocks[0].bounds().unwrap();

    let vphys = find_by_name(h1.map(), "orbital_drop_b_cushion_vphysics");
    assert_eq!(vphys.classname, "trigger_vphysics_motion");
    assert_eq!(
        vphys.properties.get("SetGravityScale").map(String::as_str),
        Some("0.25")
    );
    assert_eq!(
        vphys.properties.get("SetVelocityLimit").map(String::as_str),
        Some("420")
    );
    assert_eq!(
        vphys
            .properties
            .get("SetVelocityLimitDelta")
            .map(String::as_str),
        Some("900")
    );
    let vp_bb = vphys.blocks[0].bounds().unwrap();
    let vp_sz = vp_bb.max - vp_bb.min;
    assert!((vp_sz.x - 768.0).abs() < 1e-6);
    assert!((vp_sz.y - 768.0).abs() < 1e-6);
    assert!((vp_sz.z - 640.0).abs() < 1e-6);
    // Strictly underneath side_b_in portal bottom.
    assert!((vp_bb.max.z - b_in_bb.min.z).abs() < 1e-6);

    let grav = find_by_name(h1.map(), "orbital_drop_b_cushion_gravity");
    assert_eq!(grav.classname, "trigger_gravity");
    assert_eq!(
        grav.properties.get("gravity").map(String::as_str),
        Some("0.3")
    );
    let gr_bb = grav.blocks[0].bounds().unwrap();
    assert!((gr_bb.max.z - b_in_bb.min.z).abs() < 1e-6);
    assert!((gr_bb.max.z - gr_bb.min.z - 640.0).abs() < 1e-6);
}
