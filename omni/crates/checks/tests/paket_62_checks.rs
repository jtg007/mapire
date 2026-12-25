//! Paket 6.2 tests: economy asymmetry warning, artillery shelling and base sightline
//! advisories, and all 13 `MapZoneKind` definitions validated via `omni-checks`.

use std::collections::BTreeSet;

use glam::DVec3;
use omni_checks::{
    CheckCategory, CheckConfig, CheckContext, CheckFinding, CheckReport, FgdClassSchema, Severity,
    run_all_checks, run_all_checks_with_context,
};
use omni_map::{
    Block, Entity, Map, MapZoneKind, MapZoneTeam, build_zone_entity_keyvalues, map_zone_spec,
};

fn find<'a>(report: &'a CheckReport, code: &str) -> &'a CheckFinding {
    report
        .findings
        .iter()
        .find(|f| f.code == code)
        .unwrap_or_else(|| panic!("missing {code} in {:#?}", report.findings))
}

fn has_code(report: &CheckReport, code: &str) -> bool {
    report.findings.iter().any(|f| f.code == code)
}

fn make_box(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap()
}

fn open_arena_with_bases(be_x: f64, nf_x: f64) -> Map {
    let half = be_x.abs().max(nf_x.abs()) + 1024.0;
    let mut map = Map::new();
    map.blocks.push(make_box(
        "floor",
        [-half, -4096.0, -64.0],
        [half, 4096.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    map.entities.push(
        Entity::point("be_cv", "emp_imp_commander").with_property("origin", format!("{be_x} 0 16")),
    );
    map.entities.push(
        Entity::point("nf_cv", "emp_nf_commander").with_property("origin", format!("{nf_x} 0 16")),
    );
    map
}

fn add_node(map: &mut Map, id: &str, x: f64, y: f64, rate: &str) {
    map.entities.push(
        Entity::point(id, "emp_resource_point")
            .with_property("origin", format!("{x} {y} 16"))
            .with_property("Enabled", "1")
            .with_property("ResourcesSecond", rate),
    );
}

fn key_set(csv: &str) -> BTreeSet<String> {
    csv.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_ascii_lowercase())
        .collect()
}

fn zone_fgd_context() -> CheckContext {
    let mut ctx = CheckContext::default();
    let schemas: &[(&str, &str)] = &[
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
    for (cls, csv) in schemas {
        ctx.fgd_schemas.insert(
            (*cls).to_owned(),
            FgdClassSchema {
                is_solid: true,
                properties: key_set(csv),
                inputs: BTreeSet::new(),
                outputs: BTreeSet::new(),
            },
        );
    }
    ctx
}

#[test]
fn economy_res_asymmetry_passes_balanced_and_warns_when_lopsided() {
    let mut balanced = open_arena_with_bases(-2560.0, 2560.0);
    add_node(&mut balanced, "be_1", -2400.0, -512.0, "1");
    add_node(&mut balanced, "be_2", -2400.0, 512.0, "1");
    add_node(&mut balanced, "nf_1", 2400.0, -512.0, "1");
    add_node(&mut balanced, "nf_2", 2400.0, 512.0, "1");
    assert!(!has_code(
        &run_all_checks(&balanced),
        "economy_res_asymmetry"
    ));

    let mut lopsided = open_arena_with_bases(-2560.0, 2560.0);
    for (i, y) in [-768.0, -256.0, 256.0, 768.0].into_iter().enumerate() {
        add_node(&mut lopsided, &format!("be_{i}"), -2400.0, y, "1");
    }
    add_node(&mut lopsided, "nf_0", 2400.0, 0.0, "1");

    let rep = run_all_checks(&lopsided);
    let f = find(&rep, "economy_res_asymmetry");
    assert_eq!(f.category, CheckCategory::TacticalBalance);
    assert_eq!(f.severity, Severity::Warning);
    assert!(f.message_en.contains("4.0 Res/s"));
    assert!(f.message_en.contains("1.0 Res/s"));
    assert!(f.message_de.contains("4.0 Res/s"));
    assert!(f.message_de.contains("1.0 Res/s"));
    for forbidden in ['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'] {
        assert!(!f.message_en.contains(forbidden));
        assert!(!f.message_de.contains(forbidden));
    }
}

#[test]
fn economy_and_tactics_skip_maps_without_both_bases() {
    let mut single_team = Map::new();
    single_team.blocks.push(make_box(
        "floor",
        [-2048.0, -2048.0, -64.0],
        [2048.0, 2048.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    ));
    single_team
        .entities
        .push(Entity::point("be_cv", "emp_imp_commander").with_property("origin", "-512 0 16"));
    add_node(&mut single_team, "be_1", -640.0, 0.0, "2");
    add_node(&mut single_team, "be_2", -384.0, 0.0, "2");

    let rep = run_all_checks(&single_team);
    assert!(!has_code(&rep, "economy_res_asymmetry"));
    assert!(!has_code(&rep, "artillery_base_shelling_risk"));
    assert!(!has_code(&rep, "bases_direct_sightline"));
}

#[test]
fn open_vs_shielded_and_separated_bases_toggle_sightline_and_artillery_info() {
    let open = open_arena_with_bases(-2560.0, 2560.0);
    let open_rep = run_all_checks(&open);
    let arty = find(&open_rep, "artillery_base_shelling_risk");
    assert_eq!(arty.category, CheckCategory::TacticalBalance);
    assert_eq!(arty.severity, Severity::Info);
    let los = find(&open_rep, "bases_direct_sightline");
    assert_eq!(los.category, CheckCategory::TacticalBalance);
    assert_eq!(los.severity, Severity::Info);
    for msg in [
        &arty.message_en,
        &arty.message_de,
        &los.message_en,
        &los.message_de,
    ] {
        for forbidden in ['▾', '→', '≥', '≤', '◀', '▶', '⚠', '↺', '×'] {
            assert!(!msg.contains(forbidden));
        }
    }

    // Midfield wall blocks eye-height direct sightline between BE and NF bases.
    let mut walled = open_arena_with_bases(-2560.0, 2560.0);
    walled.blocks.push(make_box(
        "mid_wall",
        [-64.0, -512.0, 0.0],
        [64.0, 512.0, 512.0],
        "DEV/DEV_MEASUREWALL01A",
    ));
    let walled_rep = run_all_checks(&walled);
    assert!(!has_code(&walled_rep, "bases_direct_sightline"));

    // Separating bases beyond Ranged Artillery max range (~16333 HU) clears shelling risk.
    let separated = open_arena_with_bases(-9000.0, 9000.0);
    let sep_rep = run_all_checks(&separated);
    assert!(!has_code(&sep_rep, "artillery_base_shelling_risk"));
}

#[test]
fn all_13_zone_kinds_pass_fgd_team_and_model_checks() {
    let mut map = open_arena_with_bases(-2560.0, 2560.0);
    for (idx, kind) in MapZoneKind::ALL.into_iter().enumerate() {
        let spec = map_zone_spec(kind);
        let x0 = -1536.0 + (idx as f64) * 256.0;
        let blk = make_box(
            &format!("zone_blk_{idx}"),
            [x0, 512.0, 0.0],
            [x0 + 128.0, 640.0, spec.default_height_hu],
            spec.brush_material,
        );
        if let Some(cls) = spec.classname {
            for (t_idx, team) in [MapZoneTeam::All, MapZoneTeam::Be, MapZoneTeam::Nf]
                .into_iter()
                .enumerate()
            {
                let mut ent =
                    Entity::brush(format!("zone_ent_{idx}_{t_idx}"), cls, vec![blk.clone()]);
                for (k, v) in build_zone_entity_keyvalues(kind, team, 50, "tank") {
                    ent.properties.insert(k, v);
                }
                map.entities.push(ent);
            }
        } else {
            map.blocks.push(blk);
        }
    }

    let rep = run_all_checks_with_context(&map, &CheckConfig::default(), &zone_fgd_context());
    for bad_code in [
        "fgd_unknown_key",
        "fgd_unknown_input",
        "fgd_unknown_output",
        "empires_team_id_trap",
        "banned_prop_models",
    ] {
        assert!(
            !has_code(&rep, bad_code),
            "unexpected {bad_code} in {:#?}",
            rep.findings
        );
    }
}
