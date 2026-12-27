//! Headless CLI subcommand executors for `secret-asset`, `check`, `compile`, and `look`.

use std::fs;
use std::io::Write;
use std::path::Path;

use omni_session::{
    CheckFocus, ColorLutSessionSpec, EmpiresSimScenario, LookProvider, LookRequest,
    NativeCompileProfile, PlayRequest, SecretShaderSpec, Session, Severity,
    WaterLodMinimapSessionSpec, audit_io_logic_offlock, audit_map_optimization_offlock,
    economy_query_summary_offlock, rescue_query_summary_offlock, run_checks_offlock,
    simulate_io_offlock, tactics_query_summary_offlock, terrain_query_summary_offlock,
};
use serde_json::{Map as JsonMap, Value, json};

use crate::cli_secret::{CliCheckArgs, CliCompileArgs, CliLookArgs, SecretAssetKind};
use crate::gui::ViewLookProvider;

pub(crate) fn exec_secret_asset<WOut: Write>(
    project_dir: &Path,
    kind: SecretAssetKind,
    spec_path: &Path,
    stdout: &mut WOut,
) -> Result<(), String> {
    let raw = fs::read_to_string(spec_path)
        .map_err(|err| format!("failed to read `{}`: {err}", spec_path.display()))?;
    let mut session = Session::open(project_dir)
        .map_err(|err| format!("failed to open `{}`: {err}", project_dir.display()))?;
    let json_text = match kind {
        SecretAssetKind::Lut => {
            let spec: ColorLutSessionSpec = serde_json::from_str(&raw)
                .map_err(|err| format!("invalid LUT spec JSON `{}`: {err}", spec_path.display()))?;
            let res = session
                .generate_color_lut(&spec)
                .map_err(|err| format!("generate color LUT failed: {err}"))?;
            serde_json::to_string_pretty(&res)
                .map_err(|err| format!("serialize LUT result: {err}"))?
        }
        SecretAssetKind::Shader => {
            let spec: SecretShaderSpec = serde_json::from_str(&raw).map_err(|err| {
                format!("invalid shader spec JSON `{}`: {err}", spec_path.display())
            })?;
            let res = session
                .generate_secret_shader(&spec)
                .map_err(|err| format!("generate secret shader failed: {err}"))?;
            serde_json::to_string_pretty(&res)
                .map_err(|err| format!("serialize shader result: {err}"))?
        }
        SecretAssetKind::WaterlodMinimap => {
            let spec: WaterLodMinimapSessionSpec = serde_json::from_str(&raw).map_err(|err| {
                format!(
                    "invalid waterlod-minimap spec JSON `{}`: {err}",
                    spec_path.display()
                )
            })?;
            let res = session
                .generate_waterlod_minimap(&spec)
                .map_err(|err| format!("generate WaterLOD minimap failed: {err}"))?;
            serde_json::to_string_pretty(&res)
                .map_err(|err| format!("serialize WaterLOD minimap result: {err}"))?
        }
    };
    if session.dirty() {
        session
            .save()
            .map_err(|err| format!("failed to save `{}`: {err}", project_dir.display()))?;
    }
    writeln!(stdout, "{json_text}").map_err(|err| format!("stdout write error: {err}"))
}

pub(crate) fn exec_check<WOut: Write>(
    args: &CliCheckArgs,
    stdout: &mut WOut,
) -> Result<(), String> {
    let session = Session::open(&args.project_dir)
        .map_err(|err| format!("failed to open `{}`: {err}", args.project_dir.display()))?;
    let map = session.map();
    let grid = session.structural_grid_hu();

    let all = args.focus == CheckFocus::All;
    let rules = (all || args.focus == CheckFocus::Rules)
        .then(|| run_checks_offlock(map, args.players, grid));
    let terrain =
        (all || args.focus == CheckFocus::Terrain).then(|| terrain_query_summary_offlock(map));
    let tactics =
        (all || args.focus == CheckFocus::Tactics).then(|| tactics_query_summary_offlock(map));
    let economy =
        (all || args.focus == CheckFocus::Economy).then(|| economy_query_summary_offlock(map));
    let want_io = all
        || args.focus == CheckFocus::Io
        || args.sim_target.is_some()
        || args.sim_output.is_some();
    let io_audit = want_io.then(|| audit_io_logic_offlock(map));
    let io_sim =
        (args.focus == CheckFocus::Io || args.sim_target.is_some() || args.sim_output.is_some())
            .then(|| {
                simulate_io_offlock(
                    map,
                    args.sim_target.as_deref(),
                    args.sim_output.as_deref(),
                    EmpiresSimScenario::default(),
                    60.0,
                )
            });
    let rescue =
        (all || args.focus == CheckFocus::Rescue).then(|| rescue_query_summary_offlock(map));
    let optimization = (all || args.focus == CheckFocus::Optimization)
        .then(|| audit_map_optimization_offlock(map));

    let (errors, warnings, infos) = rules.as_ref().map_or((0, 0, 0), |rep| {
        let e = rep
            .findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
            .count();
        let w = rep
            .findings
            .iter()
            .filter(|f| f.severity == Severity::Warning)
            .count();
        let i = rep
            .findings
            .iter()
            .filter(|f| f.severity == Severity::Info)
            .count();
        (e, w, i)
    });

    if args.as_json {
        let mut obj = JsonMap::new();
        obj.insert("focus".to_owned(), json!(args.focus));
        obj.insert("players".to_owned(), json!(args.players));
        obj.insert("errors".to_owned(), json!(errors));
        obj.insert("warnings".to_owned(), json!(warnings));
        obj.insert("infos".to_owned(), json!(infos));
        if let Some(ref v) = rules {
            obj.insert("rules".to_owned(), json!(v));
        }
        if let Some(ref v) = terrain {
            obj.insert("terrain".to_owned(), json!(v));
        }
        if let Some(ref v) = tactics {
            obj.insert("tactics".to_owned(), json!(v));
        }
        if let Some(ref v) = economy {
            obj.insert("economy".to_owned(), json!(v));
        }
        if let Some(ref v) = io_audit {
            obj.insert("io_audit".to_owned(), json!(v));
        }
        if let Some(ref v) = io_sim {
            obj.insert("io_sim".to_owned(), json!(v));
        }
        if let Some(ref v) = rescue {
            obj.insert("rescue".to_owned(), json!(v));
        }
        if let Some(ref v) = optimization {
            obj.insert("optimization".to_owned(), json!(v));
        }
        let json_text = serde_json::to_string_pretty(&Value::Object(obj))
            .map_err(|err| format!("serialize check report: {err}"))?;
        return writeln!(stdout, "{json_text}").map_err(|err| format!("stdout write error: {err}"));
    }

    writeln!(
        stdout,
        "check ({:?}, {}p): {errors} error(s), {warnings} warning(s), {infos} info(s)",
        args.focus, args.players
    )
    .map_err(|err| format!("stdout write error: {err}"))?;
    if let Some(ref rep) = rules {
        for f in rep.findings.iter().take(20) {
            writeln!(stdout, "  [{:?}] {}: {}", f.severity, f.code, f.message_en)
                .map_err(|err| format!("stdout write error: {err}"))?;
        }
    }
    if let Some(ref io) = io_audit {
        writeln!(
            stdout,
            "  io_audit: {} broken target(s), {} zero-delay cycle(s)",
            io.broken_targets.len(),
            io.zero_delay_cycles.len()
        )
        .map_err(|err| format!("stdout write error: {err}"))?;
    }
    if let Some(ref sim) = io_sim {
        writeln!(
            stdout,
            "  io_sim: {} event(s), {} warning(s), halted_by_limit={}",
            sim.trace.len(),
            sim.warnings.len(),
            sim.halted_by_limit
        )
        .map_err(|err| format!("stdout write error: {err}"))?;
    }
    Ok(())
}

pub(crate) fn exec_compile<WOut: Write>(
    args: &CliCompileArgs,
    stdout: &mut WOut,
) -> Result<(), String> {
    let session = Session::open(&args.project_dir)
        .map_err(|err| format!("failed to open `{}`: {err}", args.project_dir.display()))?;
    let req = PlayRequest {
        profile: Some(args.profile),
        vbsp_only: args.profile == NativeCompileProfile::VbspOnly,
        cordon_only: args.profile == NativeCompileProfile::CordonOnly,
        auto_pak: true,
        launch: false,
        keep_projected_ground: args.keep_ground,
        ..PlayRequest::default()
    };
    let job = session
        .prepare_play_job(&req)
        .map_err(|err| format!("prepare compile job failed: {err}"))?;
    let res = job
        .run_compile_raw(!args.no_deploy)
        .map_err(|err| format!("compile failed: {err}"))?;

    if args.as_json {
        let json_text = serde_json::to_string_pretty(&res)
            .map_err(|err| format!("serialize PlayCompileResult: {err}"))?;
        return writeln!(stdout, "{json_text}").map_err(|err| format!("stdout write error: {err}"));
    }

    writeln!(
        stdout,
        "compile ({}): success={}, leaked={}, bsp={}, deployed={}",
        res.stage,
        res.success,
        res.leaked,
        res.bsp_path
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_owned()),
        res.deployed_bsp_path
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".to_owned()),
    )
    .map_err(|err| format!("stdout write error: {err}"))?;
    if !res.success || res.leaked {
        return Err(format!(
            "compile did not succeed cleanly (stage={}, leaked={}, rc={})",
            res.stage, res.leaked, res.return_code
        ));
    }
    Ok(())
}

pub(crate) fn exec_look<WOut: Write>(args: &CliLookArgs, stdout: &mut WOut) -> Result<(), String> {
    let session = Session::open(&args.project_dir)
        .map_err(|err| format!("failed to open `{}`: {err}", args.project_dir.display()))?;
    let leak: Vec<[f64; 3]> = session
        .last_leak()
        .map(|l| l.points.clone())
        .unwrap_or_default();
    let req = LookRequest {
        view: args.view.clone(),
        from: args.from,
        at: args.at,
        width: args.width,
        height: args.height,
        out_path: Some(args.out_png.to_string_lossy().into_owned()),
        show_chalk: true,
    };
    let provider = ViewLookProvider::new();
    let cap = provider.capture_with_chalk(
        session.map(),
        session.hidden_ids(),
        session.selection_set(),
        &leak,
        session.chalk_markers(),
        &req,
    )?;
    let json_text = serde_json::to_string_pretty(&cap)
        .map_err(|err| format!("serialize LookCapture: {err}"))?;
    writeln!(stdout, "{json_text}").map_err(|err| format!("stdout write error: {err}"))
}
