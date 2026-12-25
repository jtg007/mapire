//! Parity tests for full 57-class Empires 2.39 offline FGD fallback (Paket 6.1b).

use omni_source::{FgdCatalog, discover_empires_game_dir};

const EMPIRES_POINT_CLASSES: &[&str] = &[
    "emp_building_imp_airfactory",
    "emp_building_imp_armory",
    "emp_building_imp_barracks",
    "emp_building_imp_eng_camera",
    "emp_building_imp_eng_radar",
    "emp_building_imp_mgturret",
    "emp_building_imp_mlturret",
    "emp_building_imp_radar",
    "emp_building_imp_refinery",
    "emp_building_imp_repairstation",
    "emp_building_imp_vehiclefactory",
    "emp_building_nf_airfactory",
    "emp_building_nf_armory",
    "emp_building_nf_barracks",
    "emp_building_nf_eng_camera",
    "emp_building_nf_eng_radar",
    "emp_building_nf_mgturret",
    "emp_building_nf_mlturret",
    "emp_building_nf_radar",
    "emp_building_nf_refinery",
    "emp_building_nf_repairstation",
    "emp_building_nf_vehiclefactory",
    "emp_cap_model",
    "emp_commander_auto_target",
    "emp_eng_map_model",
    "emp_imp_ammo_crate",
    "emp_imp_commander",
    "emp_imp_health_crate",
    "emp_info_map_overview",
    "emp_info_params",
    "emp_info_player_imp",
    "emp_info_player_nf",
    "emp_logic_playercount_listener",
    "emp_logic_research_listener",
    "emp_logic_resource_drain",
    "emp_logic_resource_listener",
    "emp_logic_ticket_listener",
    "emp_nf_ammo_crate",
    "emp_nf_commander",
    "emp_nf_health_crate",
    "emp_resource_point",
    "emp_resource_point_prop",
    "emp_team_sound_pointentity",
    "emp_teamtext_pointentity",
    "emp_tutorial_bot_spawner",
    "emp_tutorial_entity",
    "emp_vehicle_preset",
    "emp_vehicle_spawner",
];

const EMPIRES_SOLID_CLASSES: &[&str] = &[
    "emp_cap_point",
    "emp_comm_restrict",
    "emp_eng_map_brush",
    "emp_eng_restrict",
    "emp_env_embers",
    "emp_infantry_restrict",
    "emp_mine_restrict",
    "emp_vehicle_repair_brush",
    "emp_vehicle_spawn_brush",
];

/// Commented out with `//` in real Empires 2.39 `bin/empires.fgd` lines 908-918.
const COMMENTED_IN_REAL_FGD: &[&str] =
    &["emp_building_imp_airfactory", "emp_building_nf_airfactory"];

fn assert_emp_info_params_choices(cat: &FgdCatalog) {
    let params = cat.get("emp_info_params").expect("emp_info_params");
    let choice_vals = |key: &str| -> Vec<&str> {
        params
            .property(key)
            .unwrap_or_else(|| panic!("missing emp_info_params.{key}"))
            .choices
            .iter()
            .map(|c| c.value.as_str())
            .collect()
    };
    assert_eq!(choice_vals("AllowedTeams"), vec!["0", "2", "3"]);
    assert_eq!(choice_vals("Skin"), vec!["0", "1", "2", "3", "4", "5", "6"]);
}

fn assert_all_classes(cat: &FgdCatalog, skip: &[&str], label: &str) {
    for cls in EMPIRES_POINT_CLASSES {
        if skip.contains(cls) {
            continue;
        }
        let entry = cat
            .get(cls)
            .unwrap_or_else(|| panic!("{label} missing PointClass `{cls}`"));
        assert!(!entry.is_solid, "{label} `{cls}` must be @PointClass");
    }
    for cls in EMPIRES_SOLID_CLASSES {
        let entry = cat
            .get(cls)
            .unwrap_or_else(|| panic!("{label} missing SolidClass `{cls}`"));
        assert!(entry.is_solid, "{label} `{cls}` must be @SolidClass");
    }
}

#[test]
fn builtin_fallback_covers_all_57_empires_classes_and_authentic_params() {
    assert_eq!(EMPIRES_POINT_CLASSES.len(), 48);
    assert_eq!(EMPIRES_SOLID_CLASSES.len(), 9);

    let cat = FgdCatalog::builtin_fallback();
    assert_all_classes(&cat, &[], "builtin_fallback");
    assert_emp_info_params_choices(&cat);

    let has_prop = |cls: &str, key: &str| cat.get(cls).unwrap().property(key).is_some();
    let has_in = |cls: &str, port: &str| cat.get(cls).unwrap().input(port).is_some();
    let has_out = |cls: &str, port: &str| cat.get(cls).unwrap().output(port).is_some();

    assert!(has_prop("emp_building_imp_mgturret", "level"));
    assert!(has_out("emp_building_nf_radar", "OnVehicleSpotted"));
    assert!(has_out("emp_building_imp_eng_camera", "OnPlayerSpotted"));
    assert!(has_prop("emp_eng_map_model", "solidOnSpawn"));
    assert!(has_prop("emp_env_embers", "particletype"));
    assert!(has_prop("emp_imp_ammo_crate", "model"));
    assert!(has_in("emp_vehicle_spawner", "SpawnVehicle"));
    assert!(
        cat.get("emp_vehicle_preset")
            .unwrap()
            .property("weaponType8")
            .is_some_and(|p| p.choices.len() == 44)
    );
    assert!(has_in("emp_team_sound_pointentity", "PlaySound"));
    assert!(has_in("emp_teamtext_pointentity", "DisplayMessage"));
    assert!(has_in("emp_tutorial_bot_spawner", "SetEnabled"));
    assert!(has_in("emp_commander_auto_target", "SetTeamNFTarget"));
    assert!(has_out("emp_tutorial_entity", "OnBEResearchStarted"));
}

#[test]
fn real_empires_fgd_matches_builtin_active_classes_and_param_choices() {
    let Some(game_dir) = discover_empires_game_dir() else {
        return;
    };
    let Ok(real) = FgdCatalog::load_empires(&game_dir) else {
        return;
    };

    assert_all_classes(&real, COMMENTED_IN_REAL_FGD, "real empires.fgd");
    assert_emp_info_params_choices(&real);
}

#[test]
fn builtin_fallback_covers_paket_62_zone_brush_classes_and_keys() {
    let cat = FgdCatalog::builtin_fallback();
    let expected: &[(&str, &str)] = &[
        ("emp_comm_restrict", "targetname,parentname"),
        ("emp_eng_restrict", "restrictImp,restrictNF,turretRestrict"),
        ("emp_mine_restrict", "targetname,parentname"),
        (
            "emp_infantry_restrict",
            "allowBE,allowNF,allowScout,allowRifleman,allowGrenadier,allowEngineer",
        ),
        (
            "trigger_hurt",
            "StartDisabled,damage,damagecap,damagetype,damagemodel,nodmgforce",
        ),
        (
            "emp_vehicle_repair_brush",
            "Enabled,BEEnabled,NFEnabled,AmountToRepair,AmmoToGive,ThinkTime",
        ),
        ("emp_vehicle_spawn_brush", "Enabled,BEEnabled,NFEnabled"),
        ("func_nav_avoid", "tags,team,start_disabled,targetname"),
        ("func_nav_prefer", "tags,team,start_disabled,targetname"),
        ("func_nav_blocker", "teamToBlock,affectsFlow,targetname"),
    ];
    for (cls, csv) in expected {
        let e = cat.get(cls).unwrap_or_else(|| panic!("missing `{cls}`"));
        assert!(e.is_solid, "`{cls}` must be @SolidClass");
        for k in csv.split(',') {
            assert!(e.property(k).is_some(), "missing `{cls}.{k}`");
        }
    }
    let hurt_bits: Vec<u32> = cat
        .get("trigger_hurt")
        .unwrap()
        .spawnflags
        .iter()
        .map(|s| s.bit)
        .collect();
    assert!(
        [1, 2, 64, 8192, 16384]
            .iter()
            .all(|b| hurt_bits.contains(b))
    );
    let vals = |c: &str, k: &str| -> Vec<&str> {
        let p = cat.get(c).unwrap().property(k).unwrap();
        p.choices.iter().map(|x| x.value.as_str()).collect()
    };
    for c in ["func_nav_avoid", "func_nav_prefer"] {
        assert_eq!(vals(c, "team"), ["-2", "2", "3"]);
        assert_eq!(vals(c, "start_disabled"), ["0", "1"]);
    }
    let b = cat.get("func_nav_blocker").unwrap();
    assert_eq!(vals("func_nav_blocker", "teamToBlock"), ["-1", "2", "3"]);
    assert_eq!(vals("func_nav_blocker", "affectsFlow"), ["0", "1"]);
    assert_eq!(b.input("BlockNav").map(|p| &*p.param_type), Some("string"));
    assert_eq!(b.input("UnblockNav").map(|p| &*p.param_type), Some("void"));
}
