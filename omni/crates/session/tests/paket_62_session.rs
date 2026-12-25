//! Paket 6.2 integration tests for `omni-session`: all 13 map zones against live and builtin
//! FGD fallback checks, 180-degree BE->NF symmetry with VMF roundtrip + hash + undo/redo,
//! economy/tactics/seed-sweep facades, and `describe` JSON roundtrips.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{env, fs};

use omni_checks::{CheckConfig, CheckContext, FgdClassSchema, run_all_checks_with_context};
use omni_session::{
    ArtilleryWeaponId, BlockSpec, Command, DescribeKind, LandscapeArchetype, MapZoneKind,
    MapZoneTeam, PositionSpec, Session, SymmetryMode, SymmetrySourceSide, analyze_artillery_range,
    analyze_map_economy, analyze_rush_timing, analyze_sightlines, analyze_walkability,
    canonical_map_hash, describe_topic, evaluate_seed_sweep, measure_map_symmetry,
    parse_commands_json,
};
use omni_source::FgdCatalog;
use serde_json::Value;

static TMP_ID: AtomicU64 = AtomicU64::new(0);
struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let p = env::temp_dir().join(format!(
            "omni_62_{tag}_{}_{}",
            std::process::id(),
            TMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn low_set<T>(items: &[T], get: impl Fn(&T) -> &str) -> BTreeSet<String> {
    items.iter().map(|i| get(i).to_ascii_lowercase()).collect()
}

fn builtin_fgd_context() -> CheckContext {
    let fgd = FgdCatalog::builtin_fallback();
    let mut ctx = CheckContext::default();
    for cls in fgd.all_classes() {
        let key = cls.classname.to_ascii_lowercase();
        ctx.known_fgd_classes.insert(key.clone());
        let schema = FgdClassSchema {
            is_solid: cls.is_solid,
            properties: low_set(&cls.properties, |p| &p.name),
            inputs: low_set(&cls.inputs, |p| &p.name),
            outputs: low_set(&cls.outputs, |p| &p.name),
        };
        ctx.fgd_schemas.insert(key, schema);
    }
    ctx
}

fn bx(min: [f64; 3], max: [f64; 3], mat: &str) -> BlockSpec {
    BlockSpec::Bounds {
        min: PositionSpec::absolute(min[0], min[1], min[2]),
        max: PositionSpec::absolute(max[0], max[1], max[2]),
        material: Some(mat.to_owned()),
    }
}

fn blk(name: &str, min: [f64; 3], max: [f64; 3], mat: &str) -> Command {
    Command::Block {
        name: Some(name.to_owned()),
        shape: bx(min, max, mat),
    }
}

fn pt(name: &str, cls: &str, pos: [f64; 3], props: &[(&str, &str)]) -> Command {
    let properties: BTreeMap<String, String> = props
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    Command::Object {
        name: Some(name.to_owned()),
        classname: cls.to_owned(),
        origin: Some(PositionSpec::absolute(pos[0], pos[1], pos[2])),
        properties,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    }
}

fn zone_cmd(kind: MapZoneKind, x: f64, y: f64, team: MapZoneTeam, damage: u32) -> Command {
    Command::PlaceZone {
        kind,
        points_xy: vec![[x, y], [x + 128.0, y + 128.0]],
        z_min: 0.0,
        z_max: 128.0,
        team,
        damage,
        nav_tags: "tank".to_owned(),
    }
}

fn sym180() -> Command {
    Command::ApplySymmetry {
        mode: SymmetryMode::Point180,
        source_side: SymmetrySourceSide::Auto,
        center_xy: [0.0, 0.0],
        swap_faction: true,
        repair_existing: true,
    }
}

fn make_be_base_session() -> Session {
    let floor = blk(
        "starter_floor",
        [-4096.0, -4096.0, -64.0],
        [4096.0, 4096.0, 0.0],
        "DEV/DEV_MEASUREGENERIC01B",
    );
    let bunker = blk(
        "be_bunker",
        [-2048.0, -768.0, 0.0],
        [-1792.0, -512.0, 128.0],
        "CONCRETE/CONCRETEWALL001A",
    );
    let door = bx(
        [-1920.0, -640.0, 0.0],
        [-1792.0, -608.0, 128.0],
        "METAL/METALWALL001A",
    );
    let gate = Command::Object {
        name: Some("be_gate".to_owned()),
        classname: "func_door".to_owned(),
        origin: None,
        properties: BTreeMap::from([("movedir".to_owned(), "0 90 0".to_owned())]),
        blocks: vec![door],
        block_ids: Vec::new(),
        connections: Vec::new(),
    };
    let defs = [
        ("map_params", "emp_info_params", [0.0, 0.0, 128.0], &[][..]),
        ("be_cmd", "emp_imp_commander", [-2048.0, -1024.0, 16.0], &[]),
        (
            "be_sp",
            "emp_info_player_imp",
            [-1920.0, -1024.0, 16.0],
            &[],
        ),
        (
            "be_rx",
            "emp_building_imp_barracks",
            [-1792.0, -896.0, 16.0],
            &[],
        ),
        (
            "be_rf",
            "emp_building_imp_refinery",
            [-1600.0, -1200.0, 16.0],
            &[("startBuilt", "1")],
        ),
        (
            "be_rs",
            "emp_resource_point",
            [-1568.0, -1200.0, 16.0],
            &[("ResourcesSecond", "1")],
        ),
    ];
    let mut cmds = vec![floor, bunker, gate];
    cmds.extend(defs.into_iter().map(|(n, c, p, k)| pt(n, c, p, k)));
    Session::new_from_commands(&cmds).expect("build BE base session")
}

#[test]
fn all_13_zones_pass_live_and_builtin_fgd_checks() {
    let mut sess = Session::new_in_memory();
    for (i, kind) in MapZoneKind::ALL.iter().copied().enumerate() {
        let out = sess
            .apply(&[zone_cmd(kind, (i as f64) * 256.0, 0.0, MapZoneTeam::Be, 50)])
            .unwrap_or_else(|e| panic!("place {kind:?}: {e}"));
        assert!(!out.created_ids.is_empty(), "no id for {kind:?}");
    }
    for team in [MapZoneTeam::Nf, MapZoneTeam::All] {
        let cmd = zone_cmd(MapZoneKind::TriggerHurt, 0.0, 256.0, team, 40);
        sess.apply(&[cmd]).expect("trigger_hurt variant");
    }
    let bad = ["fgd_unknown_key", "fgd_unknown_input", "banned_prop_models"];
    let chk = |rep: omni_session::CheckReport| -> Vec<_> {
        let keep = |f: &omni_session::CheckFinding| bad.contains(&f.code.as_str());
        rep.findings.into_iter().filter(keep).collect()
    };
    let live = chk(sess.run_checks());
    assert!(live.is_empty(), "live check errors: {live:#?}");
    let ctx = builtin_fgd_context();
    let fb = chk(run_all_checks_with_context(
        sess.map(),
        &CheckConfig::default(),
        &ctx,
    ));
    assert!(fb.is_empty(), "builtin FGD errors: {fb:#?}");
}

#[test]
fn point180_symmetry_vmf_roundtrip_hash_and_undo_redo() {
    let mut sess = make_be_base_session();
    let hash_before = canonical_map_hash(sess.map());
    sess.apply(&[sym180()]).expect("apply point180");
    let rep = measure_map_symmetry(sess.map(), SymmetryMode::Point180, [0.0, 0.0]);
    assert!(rep.is_symmetric, "expected symmetric: {rep:?}");
    let hash_sym = canonical_map_hash(sess.map());

    let tmp = TempDir::new("sym180");
    let vmf = tmp.0.join("sym180.vmf");
    sess.export_vmf(&vmf).expect("export vmf");
    let reloaded = Session::import_vmf(&vmf).expect("import vmf");
    let r_rep = measure_map_symmetry(reloaded.map(), SymmetryMode::Point180, [0.0, 0.0]);
    assert!(r_rep.is_symmetric, "vmf roundtrip: {r_rep:?}");
    assert_eq!(reloaded.map().blocks.len(), sess.map().blocks.len());
    assert_eq!(reloaded.map().entities.len(), sess.map().entities.len());

    sess.undo().expect("undo");
    assert_eq!(canonical_map_hash(sess.map()), hash_before);
    sess.redo().expect("redo");
    assert_eq!(canonical_map_hash(sess.map()), hash_sym);
}

#[test]
fn economy_tactics_seed_sweep_and_describe_roundtrip() {
    let mut sess = make_be_base_session();
    sess.apply(&[sym180()]).expect("mirror arena");
    assert!(analyze_map_economy(sess.map()).balanced);
    let has_asym = |s: &Session| {
        s.run_checks()
            .findings
            .iter()
            .any(|f| f.code == "economy_res_asymmetry")
    };
    assert!(!has_asym(&sess));

    let ctx = CheckContext::default();
    let arty = analyze_artillery_range(sess.map(), &ctx, ArtilleryWeaponId::Ranged, None);
    assert!(!arty.rings.is_empty() && arty.can_shell_enemy_base);
    assert!(!analyze_rush_timing(sess.map(), &ctx).timings.is_empty());
    assert!(analyze_sightlines(sess.map(), &ctx).bases_see_each_other);
    let walk = analyze_walkability(sess.map(), &ctx);
    assert!(walk.bases_connected_vehicles && walk.bases_connected_infantry);

    let (r, p) = ("emp_resource_point", [("ResourcesSecond", "2")]);
    sess.apply(&[
        pt("be_n1", r, [-2200.0, -900.0, 16.0], &p),
        pt("be_n2", r, [-2100.0, -1100.0, 16.0], &p),
        pt("be_n3", r, [-1950.0, -1250.0, 16.0], &p),
    ])
    .expect("skew economy");
    let skewed = analyze_map_economy(sess.map());
    assert!(!skewed.balanced && skewed.res_asymmetry_pct > 15.0 && has_asym(&sess));

    let sweep = evaluate_seed_sweep(LandscapeArchetype::Highlands, 42, 4, 4096.0, 512.0);
    assert_eq!(sweep.candidates.len(), 4);
    assert_eq!(
        sweep,
        evaluate_seed_sweep(LandscapeArchetype::Highlands, 42, 4, 4096.0, 512.0)
    );
    assert!(
        sweep
            .candidates
            .iter()
            .any(|c| c.seed == sweep.best_seed && c.is_pareto)
    );

    let all = describe_topic(DescribeKind::Command, "all").expect("describe all");
    for name in ["place_zone", "apply_symmetry", "swap_selection_be_nf"] {
        assert!(all.topics.iter().any(|t| t == name), "missing `{name}`");
        let ex = describe_topic(DescribeKind::Command, name)
            .expect("doc")
            .example
            .expect("ex");
        assert_eq!(
            parse_commands_json(&Value::Array(vec![ex]))
                .expect("parse")
                .len(),
            1
        );
    }
    assert_eq!(
        serde_json::to_string(&SymmetryMode::QuadXY).expect("quad"),
        "\"quad_xy\""
    );
}
