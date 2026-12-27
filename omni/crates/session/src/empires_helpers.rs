//! Extracted Empires compile/staging/launch helpers so `empires.rs` stays well below 600 lines.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_map::Map;
use omni_source::{
    FOLIAGE_RAD_FILENAME, GameLaunchOptions, NativeCompileProfile, PlayCompileOptions,
    PlayCompileResult, VbspDiagnostic, build_launch_plan_with_options, compile_for_play,
    discover_empires_game_dir, launch_empires_with_options,
};

use crate::empires::PreparedPlayJob;
use crate::error::SessionError;
use crate::storage::LOCAL_DIR;

static PLAY_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn maybe_launch_empires(
    resolved_game_dir: Option<PathBuf>,
    map_name: &str,
    launch_options: &GameLaunchOptions,
    diagnostics: &mut Vec<String>,
) -> Result<(bool, Option<String>), SessionError> {
    let game_dir = resolved_game_dir.ok_or_else(|| {
        SessionError::InvalidConfig(
            "cannot launch Empires: game directory not found (choose it under Mapire menu > Settings)".to_owned(),
        )
    })?;
    let launch_plan = build_launch_plan_with_options(&game_dir, map_name, launch_options)
        .ok()
        .map(|plan| plan.display_text);
    match launch_empires_with_options(&game_dir, map_name, launch_options) {
        Ok(mut child) => {
            // Reap the detached game/Steam launcher on exit so Unix never leaves zombies.
            let _ = std::thread::Builder::new()
                .name("omni-game-reaper".to_owned())
                .spawn(move || {
                    let _ = child.wait();
                });
            Ok((true, launch_plan))
        }
        Err(err) => {
            diagnostics.push(format!("launch failed: {err}"));
            Ok((false, launch_plan))
        }
    }
}

pub(crate) fn map_references_paket_63b_assets(map: &Map) -> bool {
    if map.world_properties.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("detailvbsp") && v.to_ascii_lowercase().contains("detail_omni")
    }) {
        return true;
    }
    let is_63b_mat = |raw: &str| {
        let low = raw
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        low.starts_with("omni_sky/") || low.starts_with("omni_detail/")
    };
    map.blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
        .flat_map(|b| b.faces.iter())
        .any(|f| is_63b_mat(&f.material))
        || map.entities.iter().any(|e| {
            e.properties
                .iter()
                .any(|(k, v)| k.eq_ignore_ascii_case("material") && is_63b_mat(v))
        })
}

pub(crate) fn resolve_play_staging(
    project_dir: Option<&Path>,
) -> Result<(PathBuf, String), SessionError> {
    if let Some(dir) = project_dir {
        let play_dir = dir.join(LOCAL_DIR).join("play");
        fs::create_dir_all(&play_dir).map_err(|e| {
            SessionError::io(
                format!("create play staging dir `{}`", play_dir.display()),
                e,
            )
        })?;
        let raw_name = dir
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("omni_map");
        Ok((play_dir, sanitize_play_map_name(raw_name)))
    } else {
        let seq = PLAY_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let play_dir = env::temp_dir().join(format!("omni_play_{pid}_{seq}"));
        fs::create_dir_all(&play_dir).map_err(|e| {
            SessionError::io(format!("create temp play dir `{}`", play_dir.display()), e)
        })?;
        Ok((play_dir, format!("omni_preview_{seq}")))
    }
}

fn sanitize_play_map_name(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_lowercase() || lower.is_ascii_digit() || lower == '_' {
            out.push(lower);
        } else if matches!(lower, '-' | ' ' | '.') && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "omni_map".to_owned()
    } else {
        trimmed.to_owned()
    }
}

impl PreparedPlayJob {
    /// Stages any pending 6.3b & fallback minimap assets and runs native Rust [`compile_for_play`]
    /// with explicit `copy_to_game`, returning the full [`PlayCompileResult`] for CLI automation.
    pub fn run_compile_raw(
        mut self,
        copy_to_game: bool,
    ) -> Result<PlayCompileResult, SessionError> {
        let resolved_game_dir = self.req.game_dir.clone().or_else(discover_empires_game_dir);
        let _ = self.stage_pending_63b_assets(resolved_game_dir.as_deref());
        self.stage_minimap()?;

        let profile = self.req.effective_profile();
        let resolved_lighting = self.req.lighting.resolve(profile);
        let mut lights_rad = self
            .search_roots
            .iter()
            .map(|r| r.join(FOLIAGE_RAD_FILENAME))
            .find(|p| p.is_file());
        if lights_rad.is_none()
            && resolved_lighting.static_prop_lighting
            && let Some(rad_text) = self.pending_foliage_rad.take()
            && !rad_text.is_empty()
        {
            let target = self.compile_dir.join(FOLIAGE_RAD_FILENAME);
            if crate::atomic::atomic_write_bytes(&target, rad_text.as_bytes()).is_ok() {
                lights_rad = Some(target);
            }
        }
        let options = PlayCompileOptions {
            game_dir: resolved_game_dir,
            compiler_dir: self.req.compiler_dir.clone(),
            profile,
            lighting: self.req.lighting.clone(),
            vbsp_only: profile == NativeCompileProfile::VbspOnly,
            custom_flags: self.req.custom_flags.clone(),
            lights_rad,
            auto_pak: self.req.auto_pak,
            search_roots: self.search_roots.clone(),
            copy_to_game,
            map_name: Some(self.map_name.clone()),
            ..PlayCompileOptions::default()
        };
        let mut compiled = compile_for_play(&self.vmf_path, &options)
            .map_err(|e| SessionError::Compile(format!("compile failed: {e}")))?;
        if let Some(message) = self.build_note.take() {
            compiled.diagnostics.push(VbspDiagnostic {
                code: "flat_ground_simplified".to_owned(),
                message,
                severity: "info".to_owned(),
            });
        }

        let keep_temp = self.cleanup_temp_dir
            && compiled.success
            && !compiled.leaked
            && !compiled.cancelled
            && compiled.bsp_path.is_some();
        if self.cleanup_temp_dir && !keep_temp {
            let _ = fs::remove_dir_all(&self.compile_dir);
        }
        Ok(compiled)
    }
}
