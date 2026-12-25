//! Translucent Agent Ghost Preview staging, accept, and discard backend (`Paket 8.1`).
//!
//! Stages proposed agent command batches onto a cloned temporary `History` without mutating the
//! live `Session` or Undo stack until explicitly accepted.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use omni_session::{
    ApplySummary, Command, History, Map, canonical_map_hash, parse_commands_json,
    validate_chalk_op_json,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::backend::LocalSessionBackend;
use crate::error::McpBridgeError;

/// Stored translucent preview diff produced by `apply(preview: true)` or `preview_mode`.
#[derive(Debug, Clone)]
pub struct AgentGhostPreview {
    pub id: u64,
    pub commands_json: Value,
    pub base_revision: u64,
    pub base_map_hash: [u8; 32],
    pub preview_map: Arc<Map>,
    pub created_ids: Vec<String>,
    pub modified_ids: Vec<String>,
    pub deleted_ids: Vec<String>,
    pub summary: String,
}

/// Compact MCP response returned when a batch is staged instead of applied directly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GhostPreviewSummary {
    pub staged_preview: bool,
    pub preview_id: u64,
    pub base_revision: u64,
    pub created_ids: Vec<String>,
    pub modified_ids: Vec<String>,
    pub deleted_ids: Vec<String>,
    pub summary: String,
    pub note: String,
}

impl LocalSessionBackend {
    /// Toggles automatic ghost-preview staging for mutating non-chalk `apply` calls.
    pub fn set_preview_mode(&self, enabled: bool) {
        self.preview_mode.store(enabled, Ordering::Release);
        let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        act.seq = act.seq.wrapping_add(1);
    }

    /// Returns whether non-chalk `apply` calls automatically stage translucent ghost previews.
    pub fn is_preview_mode(&self) -> bool {
        self.preview_mode.load(Ordering::Acquire)
    }

    /// Returns a cloned snapshot of the currently staged ghost preview, if any.
    pub fn ghost_preview(&self) -> Option<AgentGhostPreview> {
        self.ghost_preview
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Validates and simulates `commands_json` onto a cloned `History` without mutating `Session`.
    pub fn stage_ghost_preview(
        &self,
        commands_json: Value,
    ) -> Result<GhostPreviewSummary, McpBridgeError> {
        let map_json = strip_chalk_items(&commands_json)?;
        let commands = parse_commands_json(&map_json)?;
        if commands.is_empty() {
            return Err(McpBridgeError::Protocol(
                "ghost preview requires at least one non-chalk map command".to_owned(),
            ));
        }
        if commands
            .iter()
            .any(|c| matches!(c, Command::Undo { .. } | Command::Redo { .. }))
        {
            return Err(McpBridgeError::Protocol(
                "undo/redo commands cannot be staged as a ghost preview".to_owned(),
            ));
        }

        let (base_revision, base_map_hash, base_map) = {
            let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
            let map = guard.map();
            (
                guard.revision(),
                *canonical_map_hash(map).as_bytes(),
                map.clone(),
            )
        };
        let (next_history, outcome) = History::new(base_map)
            .apply(&commands)
            .map_err(omni_session::SessionError::from)?;
        let preview_id = self.next_preview_id.fetch_add(1, Ordering::Relaxed) + 1;
        let summary = format!(
            "+{} ~{} -{}",
            outcome.created_ids.len(),
            outcome.modified_ids.len(),
            outcome.deleted_ids.len()
        );
        let preview = AgentGhostPreview {
            id: preview_id,
            commands_json,
            base_revision,
            base_map_hash,
            preview_map: Arc::new(next_history.map().clone()),
            created_ids: outcome.created_ids.clone(),
            modified_ids: outcome.modified_ids.clone(),
            deleted_ids: outcome.deleted_ids.clone(),
            summary: summary.clone(),
        };
        {
            let mut slot = self.ghost_preview.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(preview);
        }
        {
            let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
            act.seq = act.seq.wrapping_add(1);
        }

        Ok(GhostPreviewSummary {
            staged_preview: true,
            preview_id,
            base_revision,
            created_ids: outcome.created_ids,
            modified_ids: outcome.modified_ids,
            deleted_ids: outcome.deleted_ids,
            summary,
            note: "Staged preview; accept or discard before editing further.".to_owned(),
        })
    }

    /// Commits the staged ghost preview atomically as 1 Undo step if the canonical map hash matches.
    pub fn accept_ghost_preview(&self) -> Result<Option<ApplySummary>, McpBridgeError> {
        let Some(preview) = self.ghost_preview() else {
            return Ok(None);
        };
        let applied = {
            let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
            let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
            let current_hash = *canonical_map_hash(guard.map()).as_bytes();
            if current_hash != preview.base_map_hash {
                return Err(McpBridgeError::Protocol(format!(
                    "ghost preview #{} conflict: map changed since staging (staged at revision {}, current {}); map unchanged",
                    preview.id,
                    preview.base_revision,
                    guard.revision()
                )));
            }
            let applied = guard.apply_json(&preview.commands_json)?;
            act.last_agent_undo_depth = Some(applied.undo_depth);
            act.last_tool = Some("apply".to_owned());
            act.last_summary = Some(format!(
                "Accepted preview #{} ({})",
                preview.id, preview.summary
            ));
            act.seq = act.seq.wrapping_add(1);
            applied
        };
        {
            let mut slot = self.ghost_preview.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_some_and(|p| p.id == preview.id) {
                *slot = None;
            }
        }
        Ok(Some(applied))
    }

    /// Drops the currently staged ghost preview without touching the live map.
    pub fn discard_ghost_preview(&self) -> bool {
        let removed = self
            .ghost_preview
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        let Some(preview) = removed else {
            return false;
        };
        let mut act = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        act.last_summary = Some(format!("Discarded preview #{}", preview.id));
        act.seq = act.seq.wrapping_add(1);
        true
    }
}

/// Validates any `"cmd": "chalk"` entries and filters them out so only map mutations hit `History`.
fn strip_chalk_items(commands_json: &Value) -> Result<Value, McpBridgeError> {
    let is_chalk = |v: &Value| v.get("cmd").and_then(Value::as_str) == Some("chalk");
    match commands_json {
        Value::Array(arr) => {
            let mut kept = Vec::with_capacity(arr.len());
            for v in arr {
                if is_chalk(v) {
                    validate_chalk_op_json(v)?;
                } else {
                    kept.push(v.clone());
                }
            }
            Ok(Value::Array(kept))
        }
        Value::Object(obj) => {
            if let Some(arr) = obj.get("commands").and_then(Value::as_array) {
                let mut kept = Vec::with_capacity(arr.len());
                for v in arr {
                    if is_chalk(v) {
                        validate_chalk_op_json(v)?;
                    } else {
                        kept.push(v.clone());
                    }
                }
                Ok(Value::Array(kept))
            } else if obj.contains_key("cmd") && !is_chalk(commands_json) {
                Ok(Value::Array(vec![commands_json.clone()]))
            } else if is_chalk(commands_json) {
                validate_chalk_op_json(commands_json)?;
                Ok(Value::Array(Vec::new()))
            } else {
                Err(McpBridgeError::Protocol(
                    "expected a JSON array of commands or an object with `cmd`".to_owned(),
                ))
            }
        }
        _ => Err(McpBridgeError::Protocol(
            "expected a JSON array of command objects".to_owned(),
        )),
    }
}
