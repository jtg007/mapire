use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use omni_session::{
    AutosaveConfig, BlockSpec, CheckFocus, Command, NativeCompileProfile, PositionSpec, Session,
    StarterOptions,
};

use crate::gui::GuiLaunchOptions;
use crate::{
    CliAction, CliCheckArgs, CliCompileArgs, CliLookArgs, SecretAssetKind, parse_args, run,
    usage_string, version_string,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "omni_app_test_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn version_string_matches_package_version() {
    assert_eq!(
        version_string(),
        format!("mapire {}", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn parse_args_opens_the_editor_for_double_clicks_and_map_files() {
    assert_eq!(
        parse_args(std::iter::empty::<&str>()),
        CliAction::Edit(GuiLaunchOptions::default())
    );
    for map in [
        "maps/emp_test.VMF",
        "emp_test.mapire",
        "emp_test.mapire/map.toml",
    ] {
        assert_eq!(
            parse_args([map]),
            CliAction::Edit(GuiLaunchOptions {
                project_dir: Some(map.into()),
                ..GuiLaunchOptions::default()
            })
        );
    }
    assert_eq!(
        parse_args(["notes.txt"]),
        CliAction::UnknownArgument("notes.txt".to_string())
    );
}

#[test]
fn parse_args_handles_version_flags() {
    assert_eq!(parse_args(["--version"]), CliAction::ShowVersion);
    assert_eq!(parse_args(["-V"]), CliAction::ShowVersion);
}

#[test]
fn parse_args_handles_help_flags() {
    assert_eq!(parse_args(["--help"]), CliAction::ShowUsage);
    assert_eq!(parse_args(["-h"]), CliAction::ShowUsage);
    // Not a project called `--help`.
    assert_eq!(parse_args(["compile", "--help"]), CliAction::ShowUsage);
    assert_eq!(parse_args(["check", "-h"]), CliAction::ShowUsage);
}

#[test]
fn parse_args_rejects_unknown_and_extra_arguments() {
    assert_eq!(
        parse_args(["--bogus"]),
        CliAction::UnknownArgument("--bogus".to_string())
    );
    assert_eq!(
        parse_args(["--version", "--extra"]),
        CliAction::UnknownArgument("--extra".to_string())
    );
}

#[test]
fn run_prints_version_to_stdout_on_version_flags() {
    for flag in ["--version", "-V"] {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run([flag], &mut out, &mut err);
        assert_eq!(code, ExitCode::SUCCESS);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!("mapire {}\n", env!("CARGO_PKG_VERSION"))
        );
        assert!(err.is_empty());
    }
}

#[test]
fn run_prints_usage_to_stderr_and_fails_on_unknown_flag() {
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run(["--does-not-exist"], &mut out, &mut err);
    assert_eq!(code, ExitCode::FAILURE);
    assert!(out.is_empty());
    let stderr_text = String::from_utf8(err).unwrap();
    assert!(stderr_text.contains("Unknown argument: --does-not-exist"));
    assert!(stderr_text.contains(usage_string()));
}

#[test]
fn run_prints_usage_to_stdout_on_help_flag() {
    for flag in ["--help", "-h"] {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run([flag], &mut out, &mut err);
        assert_eq!(code, ExitCode::SUCCESS);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!("{}\n", usage_string())
        );
        assert!(err.is_empty());
    }
}

#[test]
fn cli_import_brings_the_textures_beside_the_map() {
    let tmp = TempDir::new("cli_import");
    let vmf = tmp.path.join("old.vmf");
    let mut session = omni_session::Session::new_in_memory();
    session
        .apply(&[omni_session::Command::Block {
            name: Some("floor".to_owned()),
            shape: omni_session::BlockSpec::Box {
                origin: omni_session::PositionSpec::Absolute([0.0; 3]),
                size: [256.0, 256.0, 16.0],
                material: Some("my_map/grass".to_owned()),
            },
        }])
        .unwrap();
    session.export_vmf(&vmf).unwrap();
    let mats = tmp.path.join("materials/my_map");
    fs::create_dir_all(&mats).unwrap();
    fs::write(
        mats.join("grass.vmt"),
        "LightmappedGeneric\n{\n\"$basetexture\" \"my_map/meadow\"\n}\n",
    )
    .unwrap();
    fs::write(mats.join("meadow.vtf"), b"texture").unwrap();
    fs::write(mats.join("unused.vtf"), b"unused").unwrap();

    let project = tmp.path.join("new.mapire");
    let import = || {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let args = ["import", vmf.to_str().unwrap(), project.to_str().unwrap()];
        let _ = run(args, &mut out, &mut err);
        String::from_utf8(out).unwrap() + &String::from_utf8(err).unwrap()
    };
    let first = import();
    assert!(first.contains("1 blocks"), "{first}");
    let own = project.join(".omni_assets/game/materials/my_map");
    assert!(own.join("grass.vmt").is_file() && own.join("meadow.vtf").is_file());
    assert!(!own.join("unused.vtf").exists());
    let second = import();
    assert!(second.contains("is a project already"), "{second}");
}

#[test]
fn cli_run_status_and_export_roundtrip_end_to_end() {
    let tmp = TempDir::new("cli_e2e");
    let script_path = tmp.path.join("room.commands.json");
    let project_dir = tmp.path.join("Hütte Test.mapire");
    let vmf_from_run = tmp.path.join("from_run.vmf");
    let vmf_from_export = tmp.path.join("from_export.vmf");

    let script = r#"[
        {"cmd": "room", "name": "room1", "origin": [0, 0, 0], "size": [384, 256, 160]},
        {"cmd": "object", "name": "lamp", "classname": "light", "origin": "room1.center", "properties": {"_light": "255 245 220 300"}}
    ]"#;
    fs::write(&script_path, script).unwrap();

    // 1. `omni run <script> --out <project.mapire> --export-vmf <out.vmf>`
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run(
        [
            "run",
            script_path.to_str().unwrap(),
            "--out",
            project_dir.to_str().unwrap(),
            "--export-vmf",
            vmf_from_run.to_str().unwrap(),
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    let out_text = String::from_utf8(out).unwrap();
    assert!(out_text.contains("6 blocks, 1 entities"));
    assert!(vmf_from_run.is_file());
    assert!(project_dir.join("map.toml").is_file());
    assert!(project_dir.join("blocks.jsonl").is_file());
    assert!(project_dir.join("objects.jsonl").is_file());

    // 2. `omni status <project.mapire>`
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run(
        ["status", project_dir.to_str().unwrap()],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    let status_text = String::from_utf8(out).unwrap();
    assert!(status_text.contains("blocks: 6, entities: 1"));
    assert!(status_text.contains("recovered_from_autosave: false"));

    // 3. `omni export <project.mapire> <out.vmf>`
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run(
        [
            "export",
            project_dir.to_str().unwrap(),
            vmf_from_export.to_str().unwrap(),
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    assert_eq!(
        fs::read(&vmf_from_run).unwrap(),
        fs::read(&vmf_from_export).unwrap()
    );
}

#[test]
fn cli_status_reports_autosave_recovery() {
    let tmp = TempDir::new("cli_autosave");
    let project_dir = tmp.path.join("recover.mapire");
    {
        let cfg = AutosaveConfig {
            debounce: Duration::from_millis(10),
            max_delay: Duration::from_millis(25),
        };
        let mut session = Session::new_in_with_config(&project_dir, cfg).unwrap();
        session
            .apply(&[Command::Block {
                name: Some("unsaved_box".to_string()),
                shape: BlockSpec::Box {
                    origin: PositionSpec::absolute(0.0, 0.0, 0.0),
                    size: [64.0, 64.0, 64.0],
                    material: None,
                },
            }])
            .unwrap();
        session.flush_autosave().unwrap();
        // Drop without calling save() to simulate a crash after autosave.
    }

    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = run(
        ["status", project_dir.to_str().unwrap(), "--json"],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    let overview: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(overview["blocks"], 1);
    assert_eq!(overview["dirty"], true);
    assert_eq!(overview["recovered_from_autosave"], true);
}

#[test]
fn parse_args_handles_mcp_options_and_rejects_conflicts() {
    assert_eq!(
        parse_args(["mcp"]),
        CliAction::Mcp {
            project: None,
            attach: None,
        }
    );
    assert_eq!(
        parse_args(["mcp", "--project", "demo.mapire"]),
        CliAction::Mcp {
            project: Some(PathBuf::from("demo.mapire")),
            attach: None,
        }
    );
    assert_eq!(
        parse_args(["mcp", "--attach", "omni-win-1"]),
        CliAction::Mcp {
            project: None,
            attach: Some("omni-win-1".to_string()),
        }
    );
    assert!(matches!(
        parse_args(["mcp", "--project", "demo.mapire", "--attach", "omni-win-1"]),
        CliAction::UnknownArgument(_)
    ));
}

#[test]
fn parse_args_handles_secret_asset_check_compile_and_look() {
    assert_eq!(
        parse_args(["secret-asset", "demo.mapire", "lut", "lut.json"]),
        CliAction::SecretAsset {
            project_dir: PathBuf::from("demo.mapire"),
            kind: SecretAssetKind::Lut,
            spec_path: PathBuf::from("lut.json"),
        }
    );
    assert_eq!(
        parse_args(["secret-asset", "demo.mapire", "waterlod-minimap", "wl.json"]),
        CliAction::SecretAsset {
            project_dir: PathBuf::from("demo.mapire"),
            kind: SecretAssetKind::WaterlodMinimap,
            spec_path: PathBuf::from("wl.json"),
        }
    );
    assert!(matches!(
        parse_args(["secret-asset", "demo.mapire", "bogus", "x.json"]),
        CliAction::UnknownArgument(_)
    ));

    assert_eq!(
        parse_args([
            "check",
            "demo.mapire",
            "--focus",
            "io",
            "--players",
            "64",
            "--sim-target",
            "relay1",
            "--sim-output",
            "OnTrigger",
            "--json"
        ]),
        CliAction::Check(CliCheckArgs {
            project_dir: PathBuf::from("demo.mapire"),
            focus: CheckFocus::Io,
            players: 64,
            sim_target: Some("relay1".to_owned()),
            sim_output: Some("OnTrigger".to_owned()),
            as_json: true,
        })
    );
    assert!(matches!(
        parse_args(["check", "demo.mapire", "--focus", "invalid"]),
        CliAction::UnknownArgument(_)
    ));

    assert_eq!(
        parse_args([
            "compile",
            "demo.mapire",
            "--profile",
            "final_ldr_hdr",
            "--no-deploy",
            "--json"
        ]),
        CliAction::Compile(CliCompileArgs {
            project_dir: PathBuf::from("demo.mapire"),
            profile: NativeCompileProfile::FinalLdrHdr,
            no_deploy: true,
            keep_ground: false,
            as_json: true,
        })
    );
    assert!(matches!(
        parse_args(["compile", "demo.mapire", "--profile", "nope"]),
        CliAction::UnknownArgument(_)
    ));

    assert_eq!(
        parse_args([
            "look",
            "demo.mapire",
            "--out",
            "shot.png",
            "--view",
            "quad",
            "--from",
            "0,-512,256",
            "--at",
            "0,0,64",
            "--width",
            "640",
            "--height",
            "360",
        ]),
        CliAction::Look(CliLookArgs {
            project_dir: PathBuf::from("demo.mapire"),
            out_png: PathBuf::from("shot.png"),
            view: "quad".to_owned(),
            from: Some([0.0, -512.0, 256.0]),
            at: Some([0.0, 0.0, 64.0]),
            width: 640,
            height: 360,
        })
    );
    assert!(matches!(
        parse_args(["look", "demo.mapire"]),
        CliAction::UnknownArgument(_)
    ));
}

#[test]
fn cli_secret_asset_and_check_roundtrip() {
    let tmp = TempDir::new("cli_secret_weapons");
    let project_dir = tmp.path.join("emp_secret_cli.mapire");
    let mut sess =
        Session::new_from_starter(&StarterOptions::parse("canyon:small").unwrap()).unwrap();
    sess.save_as(&project_dir).unwrap();
    drop(sess);

    // 1. secret-asset lut
    let lut_spec = tmp.path.join("lut.json");
    fs::write(
        &lut_spec,
        r#"{
            "name": "sol_cli",
            "params": {"preset": "sol_desert"},
            "place_entity": {"origin": [0, 0, 128], "minfalloff": -1, "maxfalloff": -1, "targetname": "cc_sol_cli"}
        }"#,
    )
    .unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = run(
        [
            "secret-asset",
            project_dir.to_str().unwrap(),
            "lut",
            lut_spec.to_str().unwrap(),
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    let lut_json: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(lut_json["byte_len"], 98_304);
    assert!(lut_json["placed_entity_id"].is_string());

    // 2. secret-asset shader
    let sh_spec = tmp.path.join("shader.json");
    fs::write(
        &sh_spec,
        r#"{
            "namespace": "emp_cli",
            "name": "conduit",
            "kind": "energy_conduit_scroll",
            "primary_rgb": [255, 190, 40],
            "secondary_rgb": [40, 130, 255]
        }"#,
    )
    .unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = run(
        [
            "secret-asset",
            project_dir.to_str().unwrap(),
            "shader",
            sh_spec.to_str().unwrap(),
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    let sh_json: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(sh_json["material_name"], "custom/emp_cli/conduit_v1");

    // 3. secret-asset waterlod-minimap
    let wl_spec = tmp.path.join("wl.json");
    fs::write(
        &wl_spec,
        r#"{
            "map_name": "emp_secret_cli",
            "layer1_overlays": [[{"shape": "circle", "cx": 512, "cy": 512, "radius": 32, "color": [255, 80, 40, 220]}]],
            "ensure_water_lod_control": true
        }"#,
    )
    .unwrap();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = run(
        [
            "secret-asset",
            project_dir.to_str().unwrap(),
            "waterlod-minimap",
            wl_spec.to_str().unwrap(),
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    let wl_json: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(wl_json["layer1_frames"], 1);

    // 4. check --focus all --players 64 --json (exits 0 cleanly)
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = run(
        [
            "check",
            project_dir.to_str().unwrap(),
            "--focus",
            "all",
            "--players",
            "64",
            "--json",
        ],
        &mut out,
        &mut err,
    );
    assert_eq!(
        code,
        ExitCode::SUCCESS,
        "stderr: {}",
        String::from_utf8_lossy(&err)
    );
    let chk: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(chk["players"], 64);
    assert!(chk["rules"].is_object());
    assert!(chk["terrain"].is_object());
    assert!(chk["io_audit"].is_object());
    assert!(chk["optimization"].is_object());
}
