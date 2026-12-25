//! Compile-delta tracking, `< 1 s` BSP Lump-0 entity hotpatching, `.prt` portal cache,
//! cordon helpers, and Empires scenario I/O simulation methods on [`Session`].

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use omni_logic::{EmpiresSimScenario, IoSimResult, simulate_io_with_scenario};
use omni_map::{Aabb, Map, geometry_compile_hash};
use omni_source::{PortalFile, load_prt_file, parse_map_cordon_bounds, patch_bsp_entity_lump_file};
use serde::{Deserialize, Serialize};

use crate::atomic::{atomic_write_bytes, canonicalize_for_compare};
use crate::error::SessionError;
use crate::session::Session;
use crate::storage::LOCAL_DIR;

pub(crate) const COMPILE_DELTA_FILE: &str = "compile_delta.json";

/// Persisted snapshot linking the last full compiled BSP/PRT artifacts to a geometry hash.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileDeltaRecord {
    pub geometry_hash: String,
    pub bsp_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployed_bsp_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prt_path: Option<PathBuf>,
}

/// Classification of the active map relative to the last compiled `.bsp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileDeltaKind {
    NoCompiledBsp,
    EntitiesOnlyHotpatchReady,
    GeometryChangedFullCompile,
}

/// Status summary returned by [`Session::compile_delta_status`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompileDeltaStatus {
    pub kind: CompileDeltaKind,
    pub current_geometry_hash: String,
    pub last_bsp_path: Option<PathBuf>,
}

/// Outcome of a `< 1 s` BSP Lump-0 entity hotpatch operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotpatchOutcome {
    pub bsp_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deployed_bsp_path: Option<PathBuf>,
    pub entities_patched: usize,
    pub old_lump_bytes: usize,
    pub new_lump_bytes: usize,
    pub preserved_brush_models: usize,
    pub hotpatch_ms: u64,
}

pub(crate) fn load_compile_delta_and_portals(
    project_dir: &Path,
) -> (Option<CompileDeltaRecord>, Option<PortalFile>, u64) {
    let record = load_compile_delta(project_dir);
    let portals = record
        .as_ref()
        .and_then(|rec| rec.prt_path.as_deref())
        .filter(|path| path.is_file())
        .and_then(|path| load_prt_file(path).ok());
    let portal_gen = u64::from(portals.is_some());
    (record, portals, portal_gen)
}

pub(crate) fn load_compile_delta(project_dir: &Path) -> Option<CompileDeltaRecord> {
    let path = project_dir.join(LOCAL_DIR).join(COMPILE_DELTA_FILE);
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

pub(crate) fn save_compile_delta(
    project_dir: &Path,
    record: &CompileDeltaRecord,
) -> Result<(), SessionError> {
    let path = project_dir.join(LOCAL_DIR).join(COMPILE_DELTA_FILE);
    let bytes = serde_json::to_vec_pretty(record).map_err(|e| SessionError::InvalidFormat {
        path: path.clone(),
        detail: format!("serialize compile delta: {e}"),
    })?;
    atomic_write_bytes(&path, &bytes)
}

pub(crate) fn detect_prt_path(vmf_path: &Path, bsp_path: Option<&Path>) -> Option<PathBuf> {
    let next_to_vmf = vmf_path.with_extension("prt");
    if next_to_vmf.is_file() {
        return Some(next_to_vmf);
    }
    bsp_path
        .map(|p| p.with_extension("prt"))
        .filter(|p| p.is_file())
}

pub(crate) fn evaluate_compile_delta(
    map: &Map,
    record: Option<&CompileDeltaRecord>,
) -> CompileDeltaStatus {
    let current_geometry_hash = geometry_compile_hash(map);
    let Some(rec) = record else {
        return CompileDeltaStatus {
            kind: CompileDeltaKind::NoCompiledBsp,
            current_geometry_hash,
            last_bsp_path: None,
        };
    };
    if !rec.bsp_path.is_file() {
        return CompileDeltaStatus {
            kind: CompileDeltaKind::NoCompiledBsp,
            current_geometry_hash,
            last_bsp_path: None,
        };
    }
    let kind = if rec.geometry_hash == current_geometry_hash {
        CompileDeltaKind::EntitiesOnlyHotpatchReady
    } else {
        CompileDeltaKind::GeometryChangedFullCompile
    };
    CompileDeltaStatus {
        kind,
        current_geometry_hash,
        last_bsp_path: Some(rec.bsp_path.clone()),
    }
}

pub(crate) fn hotpatch_bsp_files(
    map: &Map,
    bsp_path: &Path,
    deployed_bsp_path: Option<&Path>,
) -> Result<HotpatchOutcome, SessionError> {
    let started = Instant::now();
    let summary = patch_bsp_entity_lump_file(bsp_path, map)
        .map_err(|e| SessionError::Compile(format!("BSP Lump-0 entity hotpatch failed: {e}")))?;

    let mut patched_deployed = None;
    if let Some(dep) = deployed_bsp_path
        && dep.is_file()
        && canonicalize_for_compare(dep) != canonicalize_for_compare(bsp_path)
    {
        patch_bsp_entity_lump_file(dep, map).map_err(|e| {
            SessionError::Compile(format!(
                "BSP Lump-0 entity hotpatch failed on deployed `{}`: {e}",
                dep.display()
            ))
        })?;
        patched_deployed = Some(dep.to_path_buf());
    } else if let Some(dep) = deployed_bsp_path
        && dep.is_file()
    {
        patched_deployed = Some(dep.to_path_buf());
    }

    let hotpatch_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
    Ok(HotpatchOutcome {
        bsp_path: bsp_path.to_path_buf(),
        deployed_bsp_path: patched_deployed,
        entities_patched: summary.entities_written,
        old_lump_bytes: summary.old_lump_bytes,
        new_lump_bytes: summary.new_lump_bytes,
        preserved_brush_models: summary.preserved_brush_models,
        hotpatch_ms,
    })
}

fn parse_cordon_active_flag(raw: &str) -> bool {
    let mut depth: usize = 0;
    let mut root_active: Option<bool> = None;
    let mut any_sub_block = false;
    let mut any_sub_active = false;

    for raw_line in raw.lines() {
        let trimmed = raw_line.trim();
        if trimmed == "{" {
            depth += 1;
            if depth == 2 {
                any_sub_block = true;
            }
            continue;
        }
        if trimmed == "}" {
            depth = depth.saturating_sub(1);
            continue;
        }
        let Some((k, v)) = parse_quoted_pair(trimmed) else {
            continue;
        };
        if k.eq_ignore_ascii_case("active") {
            let is_on = v.trim() == "1";
            if depth <= 1 {
                root_active = Some(is_on);
            } else if depth == 2 && is_on {
                any_sub_active = true;
            }
        }
    }

    if any_sub_block {
        root_active.unwrap_or(true) && any_sub_active
    } else {
        root_active.unwrap_or(false)
    }
}

fn parse_quoted_pair(line: &str) -> Option<(&str, &str)> {
    let first_start = line.find('"')?;
    let rest1 = &line[first_start + 1..];
    let first_end = rest1.find('"')?;
    let key = &rest1[..first_end];

    let after_key = &rest1[first_end + 1..];
    let second_start = after_key.find('"')?;
    let rest2 = &after_key[second_start + 1..];
    let second_end = rest2.find('"')?;
    let val = &rest2[..second_end];
    Some((key, val))
}

impl Session {
    /// Returns the stored compile-delta record from the last full compiled BSP, if any.
    pub fn compile_delta_record(&self) -> Option<&CompileDeltaRecord> {
        self.compile_delta.as_ref()
    }

    /// Evaluates whether the active map requires a full recompile or is eligible for `< 1 s`
    /// BSP Lump-0 entity hotpatching.
    pub fn compile_delta_status(&self) -> CompileDeltaStatus {
        evaluate_compile_delta(self.map(), self.compile_delta.as_ref())
    }

    /// Records the result of a completed full compile, persists `<project>/.local/compile_delta.json`
    /// when a project directory is active, and auto-loads `.prt` portals when present on disk.
    pub fn record_compiled_bsp(
        &mut self,
        bsp_path: PathBuf,
        deployed_bsp_path: Option<PathBuf>,
        prt_path: Option<PathBuf>,
    ) {
        let record = CompileDeltaRecord {
            geometry_hash: geometry_compile_hash(self.map()),
            bsp_path,
            deployed_bsp_path,
            prt_path: prt_path.clone(),
        };
        if let Some(dir) = self.project_dir() {
            let _ = save_compile_delta(dir, &record);
        }
        self.compile_delta = Some(record);
        if let Some(prt) = prt_path
            && prt.is_file()
            && let Ok(parsed) = load_prt_file(&prt)
        {
            self.last_portals = Some(parsed);
            self.portal_gen = self.portal_gen.wrapping_add(1);
        }
        self.bump_revision();
    }

    /// Runs a `< 1 s` BSP Lump-0 entity hotpatch directly against the last compiled `.bsp`
    /// (and deployed game `.bsp` if present) when geometry is unchanged.
    pub fn hotpatch_bsp_entities(&mut self) -> Result<HotpatchOutcome, SessionError> {
        let status = self.compile_delta_status();
        if status.kind != CompileDeltaKind::EntitiesOnlyHotpatchReady {
            let reason = match status.kind {
                CompileDeltaKind::NoCompiledBsp => {
                    "no compiled BSP found — run a full compile first"
                }
                CompileDeltaKind::GeometryChangedFullCompile => {
                    "geometry changed since last compile — run a full compile first"
                }
                CompileDeltaKind::EntitiesOnlyHotpatchReady => unreachable!(),
            };
            return Err(SessionError::Compile(reason.to_owned()));
        }
        let rec = self
            .compile_delta
            .as_ref()
            .expect("compile delta record verified present");
        let outcome =
            hotpatch_bsp_files(self.map(), &rec.bsp_path, rec.deployed_bsp_path.as_deref())?;
        self.clear_leak();
        Ok(outcome)
    }

    /// Monotonic counter incremented whenever cached `.prt` portal data changes.
    pub const fn portal_gen(&self) -> u64 {
        self.portal_gen
    }

    /// Returns the last loaded VBSP `.prt` portal file, if available.
    pub fn last_portals(&self) -> Option<&PortalFile> {
        self.last_portals.as_ref()
    }

    /// Replaces or clears the cached `.prt` portal file and bumps the session revision on change.
    pub fn set_last_portals(&mut self, portals: Option<PortalFile>) {
        if self.last_portals != portals {
            self.last_portals = portals;
            self.portal_gen = self.portal_gen.wrapping_add(1);
            self.bump_revision();
        }
    }

    /// Parses and caches a VBSP `.prt` portal file from disk, returning the loaded portal count.
    pub fn load_portals_from_file(&mut self, path: &Path) -> Result<usize, SessionError> {
        let parsed = load_prt_file(path).map_err(|e| {
            SessionError::Compile(format!("load portals `{}`: {e}", path.display()))
        })?;
        let count = parsed.portals.len();
        self.last_portals = Some(parsed);
        self.portal_gen = self.portal_gen.wrapping_add(1);
        self.bump_revision();
        Ok(count)
    }

    /// Runs a deterministic discrete-event Source I/O simulation using an Empires match scenario.
    pub fn simulate_io_with_scenario(
        &self,
        target: Option<&str>,
        output: Option<&str>,
        scenario: EmpiresSimScenario,
        max_time_s: f64,
    ) -> IoSimResult {
        simulate_io_with_scenario(self.map(), target, output, scenario, max_time_s)
    }

    /// Returns the map's configured Hammer `cordon`/`cordons` bounding box, if defined.
    pub fn cordon_bounds(&self) -> Option<Aabb> {
        parse_map_cordon_bounds(self.map())
    }

    /// Returns `true` when the map has an active Hammer `cordon` or `cordons` region enabled.
    pub fn is_cordon_active(&self) -> bool {
        let extra = &self.map().vmf_extra;
        if let Some(raw) = extra.cordon_raw.as_deref()
            && parse_cordon_active_flag(raw)
        {
            return true;
        }
        extra
            .cordons_raw
            .as_deref()
            .is_some_and(parse_cordon_active_flag)
    }
}
