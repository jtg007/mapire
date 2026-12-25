//! 3D-Chalk (`M`) human/agent session annotations (`.local/chalk.json`) and Look boundaries (`Paket 8.1`).
//!
//! Chalk markers live strictly in `.local/chalk.json` and NEVER alter `canonical_map_hash` or VMF export.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use omni_map::Map;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::atomic::atomic_write_bytes;
use crate::error::SessionError;
use crate::session::Session;
use crate::storage::LOCAL_DIR;

const CHALK_FILE: &str = "chalk.json";
pub const MAX_CHALK_MARKERS: usize = 256;
const MAX_CHALK_LABEL_CHARS: usize = 160;
const MIN_CHALK_SPAN_SQ: f64 = 1e-6;

pub const DEFAULT_HUMAN_CHALK_COLOR: [f32; 4] = [1.0, 0.82, 0.25, 1.0];
pub const DEFAULT_AGENT_CHALK_COLOR: [f32; 4] = [0.22, 0.82, 0.98, 1.0];

fn default_true() -> bool {
    true
}

fn default_agent_author() -> ChalkAuthor {
    ChalkAuthor::Agent
}

fn default_pin_kind() -> ChalkKind {
    ChalkKind::Pin
}

fn default_look_view() -> String {
    "perspective".to_owned()
}

fn default_look_width() -> u32 {
    960
}

fn default_look_height() -> u32 {
    540
}

/// Geometry shape of a 3D-Chalk annotation marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChalkKind {
    Pin,
    Box,
    Arrow,
}

/// Author of a 3D-Chalk annotation marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChalkAuthor {
    Human,
    Agent,
}

/// Single persistent 3D-Chalk annotation stored locally alongside a `.mapire` project.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChalkMarker {
    pub id: String,
    pub author: ChalkAuthor,
    pub kind: ChalkKind,
    pub pos: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_pos: Option<[f64; 3]>,
    #[serde(default)]
    pub label: String,
    pub color: [f32; 4],
    pub created_seq: u64,
}

/// JSON command payload for `{"cmd": "chalk", "op": ...}` handled inside `Session::apply_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum ChalkOp {
    Add {
        #[serde(default = "default_agent_author")]
        author: ChalkAuthor,
        #[serde(default = "default_pin_kind")]
        kind: ChalkKind,
        pos: [f64; 3],
        #[serde(default)]
        end_pos: Option<[f64; 3]>,
        #[serde(default)]
        label: String,
        #[serde(default)]
        color: Option<[f32; 4]>,
    },
    Remove {
        id: String,
    },
    Clear,
}

#[derive(Debug, Serialize, Deserialize)]
struct ChalkFile {
    next_seq: u64,
    markers: Vec<ChalkMarker>,
}

/// Request parameters for capturing an image of the current map (Paket 2.8 / 8.1 `look` tool).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookRequest {
    #[serde(default = "default_look_view")]
    pub view: String,
    #[serde(default)]
    pub from: Option<[f64; 3]>,
    #[serde(default)]
    pub at: Option<[f64; 3]>,
    #[serde(default = "default_look_width")]
    pub width: u32,
    #[serde(default = "default_look_height")]
    pub height: u32,
    #[serde(default)]
    pub out_path: Option<String>,
    #[serde(default = "default_true")]
    pub show_chalk: bool,
}

impl Default for LookRequest {
    fn default() -> Self {
        Self {
            view: default_look_view(),
            from: None,
            at: None,
            width: default_look_width(),
            height: default_look_height(),
            out_path: None,
            show_chalk: true,
        }
    }
}

/// Concise capture summary returned by a `LookProvider`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookCapture {
    pub width: u32,
    pub height: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    pub bytes_len: usize,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub png_base64: Option<String>,
}

/// Decoupled offscreen rendering boundary injected by `omni-app` (`omni-view`) into `omni-mcp`.
pub trait LookProvider: Send + Sync {
    fn capture(
        &self,
        map: &Map,
        hidden: &BTreeSet<String>,
        selection: &BTreeSet<String>,
        leak: &[[f64; 3]],
        req: &LookRequest,
    ) -> Result<LookCapture, String>;

    fn capture_with_chalk(
        &self,
        map: &Map,
        hidden: &BTreeSet<String>,
        selection: &BTreeSet<String>,
        leak: &[[f64; 3]],
        _chalk: &[ChalkMarker],
        req: &LookRequest,
    ) -> Result<LookCapture, String> {
        self.capture(map, hidden, selection, leak, req)
    }
}

impl Session {
    /// Returns all active 3D-Chalk annotation markers on this session.
    pub fn chalk_markers(&self) -> &[ChalkMarker] {
        &self.chalk_markers
    }

    /// Adds a validated 3D-Chalk marker (capped at 256), persists `.local/chalk.json` atomically,
    /// and bumps `revision()`. Never modifies `Map`, Undo history, or `canonical_map_hash`.
    pub fn add_chalk_marker(
        &mut self,
        author: ChalkAuthor,
        kind: ChalkKind,
        pos: [f64; 3],
        end_pos: Option<[f64; 3]>,
        label: String,
        color: Option<[f32; 4]>,
    ) -> Result<ChalkMarker, SessionError> {
        if self.chalk_markers.len() >= MAX_CHALK_MARKERS {
            return Err(SessionError::InvalidConfig(format!(
                "chalk marker limit ({MAX_CHALK_MARKERS}) reached; remove or clear markers first"
            )));
        }
        let resolved_color = validate_chalk_inputs(kind, pos, end_pos, color, author)?;
        let prev_next_seq = self.chalk_next_seq;
        let seq = self.chalk_next_seq.max(1);
        self.chalk_next_seq = seq.saturating_add(1);
        let marker = ChalkMarker {
            id: format!("chalk-{seq}"),
            author,
            kind,
            pos,
            end_pos,
            label: sanitize_label(&label),
            color: resolved_color,
            created_seq: seq,
        };
        self.chalk_markers.push(marker.clone());
        if let Err(err) =
            persist_chalk_markers(self.project_dir(), &self.chalk_markers, self.chalk_next_seq)
        {
            self.chalk_markers.pop();
            self.chalk_next_seq = prev_next_seq;
            return Err(err);
        }
        self.bump_revision();
        Ok(marker)
    }

    /// Removes a 3D-Chalk marker by `id`, persisting `.local/chalk.json` and bumping `revision()`.
    pub fn remove_chalk_marker(&mut self, id: &str) -> bool {
        let target = id.trim();
        let Some(pos) = self.chalk_markers.iter().position(|m| m.id == target) else {
            return false;
        };
        self.chalk_markers.remove(pos);
        if let Err(err) =
            persist_chalk_markers(self.project_dir(), &self.chalk_markers, self.chalk_next_seq)
        {
            eprintln!("omni-session: failed to persist chalk removal: {err}");
        }
        self.bump_revision();
        true
    }

    /// Removes all 3D-Chalk markers, persisting `.local/chalk.json` and bumping `revision()`.
    pub fn clear_chalk_markers(&mut self) -> usize {
        let count = self.chalk_markers.len();
        if count == 0 {
            return 0;
        }
        self.chalk_markers.clear();
        if let Err(err) =
            persist_chalk_markers(self.project_dir(), &self.chalk_markers, self.chalk_next_seq)
        {
            eprintln!("omni-session: failed to persist chalk clear: {err}");
        }
        self.bump_revision();
        count
    }
}

pub(crate) fn parse_chalk_ops(raw_items: &[(usize, &Value)]) -> Result<Vec<ChalkOp>, SessionError> {
    let mut ops = Vec::with_capacity(raw_items.len());
    for &(idx, item) in raw_items {
        let op: ChalkOp =
            serde_json::from_value(item.clone()).map_err(|e| SessionError::CommandJson {
                index: Some(idx),
                cmd: Some("chalk".to_owned()),
                message: e.to_string(),
                expected: crate::describe_commands_81::expected_command_shape_81("chalk"),
            })?;
        ops.push(op);
    }
    Ok(ops)
}

pub(crate) fn validate_chalk_batch(
    existing: &[ChalkMarker],
    ops: &[ChalkOp],
) -> Result<(), SessionError> {
    let mut projected_ids: BTreeSet<&str> = existing.iter().map(|m| m.id.as_str()).collect();
    let mut pending_adds = 0usize;
    for op in ops {
        match op {
            ChalkOp::Add {
                author,
                kind,
                pos,
                end_pos,
                color,
                ..
            } => {
                validate_chalk_inputs(*kind, *pos, *end_pos, *color, *author)?;
                pending_adds += 1;
                if projected_ids.len() + pending_adds > MAX_CHALK_MARKERS {
                    return Err(SessionError::InvalidConfig(format!(
                        "chalk batch would exceed limit of {MAX_CHALK_MARKERS} markers"
                    )));
                }
            }
            ChalkOp::Remove { id } => {
                if id.trim().is_empty() {
                    return Err(SessionError::InvalidConfig(
                        "chalk remove requires non-empty `id`".to_owned(),
                    ));
                }
                projected_ids.remove(id.trim());
            }
            ChalkOp::Clear => {
                projected_ids.clear();
                pending_adds = 0;
            }
        }
    }
    Ok(())
}

pub(crate) fn is_chalk_value(item: &Value) -> bool {
    item.get("cmd").and_then(Value::as_str) == Some("chalk")
}

/// Returns `true` when `commands_json` contains at least one item and every item is `"cmd": "chalk"`.
pub fn is_pure_chalk_commands_json(commands_json: &Value) -> bool {
    let Ok(items) = crate::facade::extract_raw_command_items(commands_json) else {
        return false;
    };
    !items.is_empty() && items.iter().all(|item| is_chalk_value(item))
}

/// Validates a single JSON `"cmd": "chalk"` object without mutating session state.
pub fn validate_chalk_op_json(item: &Value) -> Result<(), SessionError> {
    let op: ChalkOp =
        serde_json::from_value(item.clone()).map_err(|e| SessionError::CommandJson {
            index: None,
            cmd: Some("chalk".to_owned()),
            message: e.to_string(),
            expected: crate::describe_commands_81::expected_command_shape_81("chalk"),
        })?;
    match op {
        ChalkOp::Add {
            author,
            kind,
            pos,
            end_pos,
            color,
            ..
        } => {
            validate_chalk_inputs(kind, pos, end_pos, color, author)?;
        }
        ChalkOp::Remove { id } => {
            if id.trim().is_empty() {
                return Err(SessionError::InvalidConfig(
                    "chalk remove requires non-empty `id`".to_owned(),
                ));
            }
        }
        ChalkOp::Clear => {}
    }
    Ok(())
}

fn validate_chalk_inputs(
    kind: ChalkKind,
    pos: [f64; 3],
    end_pos: Option<[f64; 3]>,
    color: Option<[f32; 4]>,
    author: ChalkAuthor,
) -> Result<[f32; 4], SessionError> {
    if !pos.iter().all(|v| v.is_finite()) {
        return Err(SessionError::InvalidConfig(
            "chalk `pos` coordinates must be finite".to_owned(),
        ));
    }
    if let Some(ep) = end_pos
        && !ep.iter().all(|v| v.is_finite())
    {
        return Err(SessionError::InvalidConfig(
            "chalk `end_pos` coordinates must be finite".to_owned(),
        ));
    }
    if matches!(kind, ChalkKind::Box | ChalkKind::Arrow) {
        let Some(ep) = end_pos else {
            return Err(SessionError::InvalidConfig(
                "chalk `box` and `arrow` markers require `end_pos`".to_owned(),
            ));
        };
        let (dx, dy, dz) = (ep[0] - pos[0], ep[1] - pos[1], ep[2] - pos[2]);
        if dx * dx + dy * dy + dz * dz < MIN_CHALK_SPAN_SQ {
            return Err(SessionError::InvalidConfig(
                "chalk `box` and `arrow` markers require distinct `pos` and `end_pos`".to_owned(),
            ));
        }
    }
    let resolved = color.unwrap_or(match author {
        ChalkAuthor::Human => DEFAULT_HUMAN_CHALK_COLOR,
        ChalkAuthor::Agent => DEFAULT_AGENT_CHALK_COLOR,
    });
    if !resolved.iter().all(|v| v.is_finite()) {
        return Err(SessionError::InvalidConfig(
            "chalk `color` components must be finite".to_owned(),
        ));
    }
    Ok(resolved.map(|c| c.clamp(0.0, 1.0)))
}

fn sanitize_label(raw: &str) -> String {
    raw.trim().chars().take(MAX_CHALK_LABEL_CHARS).collect()
}

pub(crate) fn load_chalk_markers(project_dir: &Path) -> (Vec<ChalkMarker>, u64) {
    let path = project_dir.join(LOCAL_DIR).join(CHALK_FILE);
    let Ok(bytes) = fs::read(path) else {
        return (Vec::new(), 1);
    };
    if let Ok(mut file) = serde_json::from_slice::<ChalkFile>(&bytes) {
        file.markers.truncate(MAX_CHALK_MARKERS);
        let max_seen = file
            .markers
            .iter()
            .map(|m| m.created_seq)
            .max()
            .unwrap_or(0);
        return (file.markers, file.next_seq.max(max_seen.saturating_add(1)));
    }
    if let Ok(mut list) = serde_json::from_slice::<Vec<ChalkMarker>>(&bytes) {
        list.truncate(MAX_CHALK_MARKERS);
        let max_seen = list.iter().map(|m| m.created_seq).max().unwrap_or(0);
        return (list, max_seen.saturating_add(1));
    }
    (Vec::new(), 1)
}

pub(crate) fn persist_chalk_markers(
    project_dir: Option<&Path>,
    markers: &[ChalkMarker],
    next_seq: u64,
) -> Result<(), SessionError> {
    let Some(dir) = project_dir else {
        return Ok(());
    };
    let payload = ChalkFile {
        next_seq: next_seq.max(1),
        markers: markers.to_vec(),
    };
    let mut bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| SessionError::InvalidConfig(format!("serialize chalk markers failed: {e}")))?;
    bytes.push(b'\n');
    atomic_write_bytes(&dir.join(LOCAL_DIR).join(CHALK_FILE), &bytes)
}

pub(crate) fn remove_chalk_file(project_dir: &Path) -> Result<(), SessionError> {
    let path = project_dir.join(LOCAL_DIR).join(CHALK_FILE);
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(SessionError::io(
            format!("remove stale chalk file `{}`", path.display()),
            err,
        )),
    }
}
