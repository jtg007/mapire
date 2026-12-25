//! Unit and real-FGD integration tests for Paket 4.2a FGD I/O port parsing, inheritance,
//! `@ExtendClass` merging, `builtin_fallback()` coverage, and `FgdClassSchema` compatibility.

use std::collections::BTreeSet;

use omni_map::{CheckContext, FgdClassSchema};
use omni_source::{FgdCatalog, FgdIoPort, discover_empires_game_dir, read_vmf};

#[test]
fn parses_io_ports_concat_case_insensitivity_and_default_choices() {
    let fgd = r#"
@BaseClass = BaseIo [
    // Ensure a property literally named `input` is not mis-parsed as an I/O port.
    input(string) : "Literal Property" : "abc"
    gametitle(choices) : "Display Game Title" : 0 : "Game Title shown on start." = [
        0 : "No"
        1 : "Yes"
    ]
    mode(choices) : "Mode" : 1 = [
        0 : "Off"
        1 : "On"
    ]
    INPUT Open(void): "Base " + "open desc"
    Output OnTriggered( void ) : "Base output"
    input Silent()
]

@PointClass base(BaseIo) = test_ent : "Test entity" [
    // Subclass overrides `open` case-insensitively with a new param_type and description.
    input open(integer) : "Override open"
    output OnDone(string):"Done " + "description"
]
"#;

    let cat = FgdCatalog::from_fgd_str(fgd);
    let ent = cat.get("test_ent").expect("test_ent");

    assert_eq!(
        ent.property("input")
            .and_then(|p| p.default_value.as_deref()),
        Some("abc")
    );

    let gt = ent.property("gametitle").expect("gametitle");
    assert_eq!(gt.default_value.as_deref(), Some("0"));
    assert_eq!(gt.description, "Game Title shown on start.");
    assert_eq!(gt.choices.len(), 2);

    let mode = ent.property("mode").expect("mode");
    assert_eq!(mode.default_value.as_deref(), Some("1"));
    assert_eq!(mode.choices.len(), 2);

    // Override replaced base port instead of duplicating it.
    let open_ports: Vec<&FgdIoPort> = ent
        .inputs
        .iter()
        .filter(|p| p.name.eq_ignore_ascii_case("open"))
        .collect();
    assert_eq!(open_ports.len(), 1);
    assert_eq!(open_ports[0].param_type, "integer");
    assert_eq!(open_ports[0].description, "Override open");

    let silent = ent.input("silent").expect("silent");
    assert_eq!(silent.param_type, "void");
    assert_eq!(silent.description, "");

    let on_trig = ent.output("ontriggered").expect("OnTriggered");
    assert_eq!(on_trig.param_type, "void");
    assert_eq!(on_trig.description, "Base output");

    let on_done = ent.output("ONDONE").expect("OnDone");
    assert_eq!(on_done.param_type, "string");
    assert_eq!(on_done.description, "Done description");
}

#[test]
fn extend_class_merges_io_ports_before_and_after_target_definition() {
    let fgd = r#"
@ExtendClass = ext_target [
    input EarlyExt(float) : "Defined before target"
]

@BaseClass = ExtBase [
    input BasePing(void) : "From base"
    output OnBase(void) : "Base event"
]

@PointClass base(ExtBase) = ext_target : "Extended entity" [
    input BasePing(string) : "Overridden in target"
]

@ExtendClass = ext_target [
    output OnLateExt(integer) : "Defined after target"
    input baseping(integer) : "Overridden by late extend"
]
"#;

    let cat = FgdCatalog::from_fgd_str(fgd);
    let ent = cat.get("ext_target").expect("ext_target");
    assert!(ent.input("earlyext").is_some());
    assert!(ent.output("onbase").is_some());
    assert!(ent.output("onlateext").is_some());

    let pings: Vec<&FgdIoPort> = ent
        .inputs
        .iter()
        .filter(|p| p.name.eq_ignore_ascii_case("baseping"))
        .collect();
    assert_eq!(pings.len(), 1);
    assert_eq!(pings[0].param_type, "integer");
    assert_eq!(pings[0].description, "Overridden by late extend");

    // Verify all_classes() and CheckContext::fgd_schemas interoperability.
    let mut ctx = CheckContext::default();
    for cls in cat.all_classes() {
        ctx.fgd_schemas.insert(
            cls.classname.to_ascii_lowercase(),
            FgdClassSchema {
                is_solid: cls.is_solid,
                properties: cls
                    .properties
                    .iter()
                    .map(|p| p.name.to_ascii_lowercase())
                    .collect(),
                inputs: cls
                    .inputs
                    .iter()
                    .map(|p| p.name.to_ascii_lowercase())
                    .collect(),
                outputs: cls
                    .outputs
                    .iter()
                    .map(|p| p.name.to_ascii_lowercase())
                    .collect(),
            },
        );
    }
    let schema = ctx.fgd_schemas.get("ext_target").expect("schema");
    assert!(!schema.is_solid);
    assert!(schema.inputs.contains("earlyext"));
    assert!(schema.inputs.contains("baseping"));
    assert!(schema.outputs.contains("onlateext"));
}

#[test]
fn builtin_fallback_covers_worldspawn_lights_sprites_logic_and_core_io() {
    let cat = FgdCatalog::builtin_fallback();

    let world = cat.get("worldspawn").expect("worldspawn");
    assert!(world.is_solid);
    for key in [
        "message",
        "skyname",
        "chaptertitle",
        "startdark",
        "gametitle",
        "detailmaterial",
        "detailvbsp",
        "maxpropscreenwidth",
        "minpropscreenwidth",
        "coldworld",
    ] {
        assert!(world.property(key).is_some(), "worldspawn missing `{key}`");
    }

    let cases: &[(&str, &[&str], &[&str])] = &[
        (
            "func_door",
            &[
                "Kill", "Open", "Close", "Toggle", "Lock", "Unlock", "SetSpeed",
            ],
            &["OnUser1", "OnOpen", "OnClose"],
        ),
        (
            "func_brush",
            &[
                "Enable",
                "Disable",
                "Alpha",
                "Color",
                "SetExcluded",
                "SetInvert",
            ],
            &["OnUser1"],
        ),
        (
            "trigger_once",
            &["Enable", "Disable", "Toggle", "DisableAndEndTouch"],
            &["OnTrigger", "OnStartTouch"],
        ),
        (
            "trigger_multiple",
            &["Enable", "Disable", "TouchTest"],
            &["OnTrigger", "OnTouching", "OnNotTouching"],
        ),
        (
            "light",
            &["TurnOn", "TurnOff", "Toggle", "SetPattern", "FadeToPattern"],
            &["OnUser1"],
        ),
        (
            "light_dynamic",
            &[
                "TurnOn",
                "TurnOff",
                "Toggle",
                "Color",
                "brightness",
                "distance",
                "spotlight_radius",
            ],
            &["OnUser1"],
        ),
        (
            "light_spot",
            &["TurnOn", "TurnOff", "Toggle", "SetPattern"],
            &["OnUser1"],
        ),
        (
            "env_sprite",
            &[
                "Alpha",
                "Color",
                "ColorRedValue",
                "SetScale",
                "ShowSprite",
                "HideSprite",
                "ToggleSprite",
            ],
            &["OnUser1"],
        ),
        (
            "emp_cap_point",
            &[
                "InputNFEnable",
                "InputNFDisable",
                "InputImpEnable",
                "InputImpDisable",
            ],
            &["OnNFCap", "OnImpCap", "OnNeutral"],
        ),
        (
            "emp_resource_point",
            &["InputEnable", "InputDisable"],
            &["OnEnable", "OnDisable", "OnNFBuilt", "OnImpBuilt"],
        ),
        (
            "emp_resource_point_prop",
            &["InputEnable", "InputDisable"],
            &[],
        ),
        (
            "emp_building_imp_barracks",
            &["SetHealth", "Destroy", "RecycleStart", "SabotageStart"],
            &["OnBuilt", "OnNFBuilt", "OnImpBuilt", "OnKill"],
        ),
        (
            "emp_building_nf_refinery",
            &["SetHealth", "Destroy", "RecycleCancel"],
            &["OnRecycleComplete"],
        ),
        (
            "emp_eng_map_brush",
            &[
                "InputDisable",
                "InputNeutralEnable",
                "InputNFEnable",
                "InputImpEnable",
            ],
            &["OnNFBuilt", "OnImpBuilt", "OnKill"],
        ),
        (
            "emp_vehicle_repair_brush",
            &["Enable", "Disable", "BEEnable", "NFDisable"],
            &["OnVehicleCustomized"],
        ),
        (
            "emp_vehicle_spawn_brush",
            &["Enable", "Disable", "BEEnable", "NFDisable"],
            &["OnVehicleCustomized"],
        ),
        (
            "logic_relay",
            &["Enable", "Disable", "Trigger", "Toggle", "CancelPending"],
            &["OnSpawn", "OnTrigger"],
        ),
        (
            "logic_auto",
            &[],
            &["OnMapSpawn", "OnMultiNewMap", "OnMultiNewRound"],
        ),
        (
            "math_counter",
            &[
                "Add", "Subtract", "Multiply", "Divide", "SetValue", "GetValue",
            ],
            &["OutValue", "OnHitMin", "OnHitMax", "OnGetValue"],
        ),
    ];

    for (cls_name, req_in, req_out) in cases {
        let cls = cat
            .get(cls_name)
            .unwrap_or_else(|| panic!("missing `{cls_name}` in builtin_fallback"));
        for inp in *req_in {
            assert!(
                cls.input(inp).is_some(),
                "`{cls_name}` missing input `{inp}`"
            );
        }
        for out in *req_out {
            assert!(
                cls.output(out).is_some(),
                "`{cls_name}` missing output `{out}`"
            );
        }
    }

    assert!(cat.all_classes().count() >= 35);
    assert!(
        cat.get("light_dynamic")
            .unwrap()
            .property("brightness")
            .is_some()
    );
    assert!(
        cat.get("light_spot")
            .unwrap()
            .property("_inner_cone")
            .is_some()
    );
    assert!(
        cat.get("env_sprite")
            .unwrap()
            .property("GlowProxySize")
            .is_some()
    );
}

#[test]
fn real_empires_fgd_parses_io_ports_and_worldspawn_when_installed() {
    let explicit = omni_source::discover_dedicated_server(None)
        .map(|srv| srv.root_dir.join("bin").join("empires.fgd"))
        .filter(|p| p.is_file());
    let cat = if let Some(explicit) = explicit {
        FgdCatalog::load_from_file(&explicit).expect("load explicit empires.fgd")
    } else if let Some(game_dir) = discover_empires_game_dir() {
        match FgdCatalog::load_empires(&game_dir) {
            Ok(c) => c,
            Err(_) => return,
        }
    } else {
        return;
    };

    let cap = cat.get("emp_cap_point").expect("emp_cap_point");
    assert!(cap.output("OnNFCap").is_some());
    assert!(cap.output("OnImpCap").is_some());
    assert!(cap.input("InputNFEnable").is_some());
    assert!(cap.input("InputImpDisable").is_some());

    let door = cat.get("func_door").expect("func_door");
    assert!(door.input("Open").is_some());
    assert!(door.input("Close").is_some());
    assert!(door.input("Toggle").is_some());
    assert!(door.output("OnOpen").is_some());

    let dlight = cat.get("light_dynamic").expect("light_dynamic");
    assert!(dlight.input("TurnOn").is_some());
    assert!(dlight.input("TurnOff").is_some());
    assert!(dlight.input("Color").is_some());
    assert!(dlight.input("brightness").is_some());

    let world = cat.get("worldspawn").expect("worldspawn");
    assert!(world.property("skyname").is_some());
    assert!(world.property("message").is_some());
    let gametitle = world.property("gametitle").expect("worldspawn.gametitle");
    assert_eq!(gametitle.choices.len(), 2);
}

#[test]
fn extend_class_preserves_description_and_spawnflags_allow_fourth_desc_field() {
    let fgd = r#"
@PointClass = desc_target [
    spawnflags(flags) = [
        1 : "Start On" : 0 : "Optional 4th description field"
        2 : "Silent" : 1
    ]
]
@ExtendClass = desc_target : "Extended description" [
    foo(string) : "Foo" : "bar"
]
"#;
    let cat = FgdCatalog::from_fgd_str(fgd);
    let ent = cat.get("desc_target").expect("desc_target");
    assert_eq!(ent.description, "Extended description");
    assert_eq!(ent.spawnflags.len(), 2);
    assert_eq!(ent.spawnflags[0].bit, 1);
    assert!(!ent.spawnflags[0].default_on);
    assert_eq!(ent.spawnflags[1].bit, 2);
    assert!(ent.spawnflags[1].default_on);
    assert!(ent.property("foo").is_some());
}

#[test]
fn builtin_fallback_covers_starter_and_emp_template_authentic_fgd_keys() {
    let builtin = FgdCatalog::builtin_fallback();
    let fog = builtin
        .get("env_fog_controller")
        .expect("env_fog_controller");
    for key in [
        "fogmaxdensity",
        "foglerptime",
        "fogcolor2",
        "fogdir",
        "use_angles",
        "fogblend",
        "zoomfogscale",
        "HDRColorScale",
    ] {
        assert!(
            fog.property(key).is_some(),
            "env_fog_controller missing `{key}`"
        );
    }

    let sun = builtin.get("light_environment").expect("light_environment");
    for key in [
        "_ambientHDR",
        "_AmbientScaleHDR",
        "_lightHDR",
        "_lightscaleHDR",
        "SunSpreadAngle",
    ] {
        assert!(
            sun.property(key).is_some(),
            "light_environment missing `{key}`"
        );
    }

    let brush = builtin.get("func_brush").expect("func_brush");
    assert!(
        brush.property("InputFilter").is_some(),
        "func_brush missing InputFilter"
    );

    let Some(srv) = omni_source::discover_dedicated_server(None) else {
        return;
    };
    let tmpl = srv.game_dir.join("mapsrc").join("emp_template.vmf");
    let fgd_path = srv.root_dir.join("bin").join("empires.fgd");
    if !tmpl.is_file() || !fgd_path.is_file() {
        return;
    }
    let real = FgdCatalog::load_from_file(&fgd_path).expect("load empires.fgd");
    let map = read_vmf(&tmpl).expect("read emp_template.vmf");
    let universal: BTreeSet<&str> = [
        "classname",
        "id",
        "hammerid",
        "origin",
        "angles",
        "targetname",
        "parentname",
        "spawnflags",
        "model",
        "skin",
        "rendermode",
        "renderamt",
        "rendercolor",
        "renderfx",
        "disableshadows",
        "disablereceiveshadows",
        "fademindist",
        "fademaxdist",
    ]
    .into_iter()
    .collect();

    for ent in &map.entities {
        let Some(builtin_cls) = builtin.get(&ent.classname) else {
            continue;
        };
        let Some(real_cls) = real.get(&ent.classname) else {
            continue;
        };
        for key in ent.properties.keys() {
            let kl = key.to_ascii_lowercase();
            if universal.contains(kl.as_str()) {
                continue;
            }
            if real_cls.property(key).is_some() {
                assert!(
                    builtin_cls.property(key).is_some(),
                    "builtin_fallback `{}` missing authentic FGD key `{key}` used in emp_template.vmf",
                    ent.classname
                );
            }
        }
    }
}
