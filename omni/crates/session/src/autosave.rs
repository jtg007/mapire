use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use omni_commands::History;
use omni_map::{DisplacementGrid, Map};
use serde::{Deserialize, Serialize};

use crate::atomic::atomic_write_bytes;
use crate::error::SessionError;
use crate::lock::unix_now_ms;
use crate::storage::{
    BLOCKS_JSONL_FILE, LOCAL_DIR, MAP_TOML_FILE, OBJECTS_JSONL_FILE, PROJECT_FORMAT_VERSION,
    ProjectMetadata, SavedFilesChecksum, serialize_project_files,
};
use crate::storage_terrain::{
    parse_blocks_jsonl_with_tiles, parse_objects_jsonl_with_tiles, validate_disp_tile_filename,
};

const AUTOSAVE_DIR: &str = "autosave";
const SNAPSHOT_FILE: &str = "snapshot.json";

/// Timing knobs for the background autosave worker (default cap is 250 ms, well under 1 s).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AutosaveConfig {
    pub debounce: Duration,
    pub max_delay: Duration,
}

impl Default for AutosaveConfig {
    fn default() -> Self {
        Self {
            debounce: Duration::from_millis(100),
            max_delay: Duration::from_millis(250),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct AutosavePayload {
    map_toml: String,
    blocks_jsonl: String,
    objects_jsonl: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    history_json: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    terrain_tiles: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct AutosaveEnvelope {
    format_version: u32,
    generation: u64,
    history_seq: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ever_issued_ids: Vec<String>,
    saved_unix_ms: u128,
    dirty_since_save: bool,
    baseline_checksum: Option<SavedFilesChecksum>,
    payload_blake3: String,
    payload: AutosavePayload,
}

#[derive(Debug, Clone)]
pub struct AutosaveSnapshot {
    pub generation: u64,
    pub metadata: ProjectMetadata,
    pub history: History,
    pub dirty_since_save: bool,
    pub baseline_checksum: Option<SavedFilesChecksum>,
}

pub struct RecoveredAutosave {
    pub generation: u64,
    pub metadata: ProjectMetadata,
    pub history: History,
    pub dirty_since_save: bool,
    pub baseline_checksum: Option<SavedFilesChecksum>,
}

struct WorkerState {
    pending: Option<AutosaveSnapshot>,
    first_pending_at: Option<Instant>,
    last_pending_at: Option<Instant>,
    latest_scheduled_gen: u64,
    flushed_gen: u64,
    writing: bool,
    flush_requested: bool,
    last_error: Option<String>,
    shutdown: bool,
}

/// Coalescing background autosave worker using `Arc<(Mutex, Condvar)>`.
pub struct AutosaveWorker {
    shared: Arc<(Mutex<WorkerState>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl AutosaveWorker {
    pub fn start(project_dir: PathBuf, config: AutosaveConfig) -> Result<Self, SessionError> {
        let shared = Arc::new((
            Mutex::new(WorkerState {
                pending: None,
                first_pending_at: None,
                last_pending_at: None,
                latest_scheduled_gen: 0,
                flushed_gen: 0,
                writing: false,
                flush_requested: false,
                last_error: None,
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let worker_shared = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name("omni-autosave".to_owned())
            .spawn(move || worker_loop(&project_dir, config, &worker_shared))
            .map_err(|e| SessionError::io("spawn autosave worker thread", e))?;

        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    pub fn schedule(&self, snapshot: AutosaveSnapshot) {
        let (lock, cvar) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if state.first_pending_at.is_none() {
            state.first_pending_at = Some(now);
        }
        state.last_pending_at = Some(now);
        state.latest_scheduled_gen = state.latest_scheduled_gen.max(snapshot.generation);
        state.pending = Some(snapshot);
        cvar.notify_all();
    }

    /// Discards any queued autosave and waits for any in-flight autosave disk write to finish
    /// so `clear_autosave` during an explicit `save()` can never race a background write.
    pub fn discard_pending(&self) {
        let (lock, cvar) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.pending = None;
        state.first_pending_at = None;
        state.last_pending_at = None;
        state.flush_requested = false;
        while state.writing && !state.shutdown {
            state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.flushed_gen = state.latest_scheduled_gen;
        cvar.notify_all();
    }

    pub fn flush(&self) -> Result<(), SessionError> {
        let (lock, cvar) = &*self.shared;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        let target = state.latest_scheduled_gen;
        if target == 0 || state.flushed_gen >= target {
            return match state.last_error.take() {
                Some(err) => Err(SessionError::Autosave(err)),
                None => Ok(()),
            };
        }
        state.flush_requested = true;
        cvar.notify_all();

        while state.flushed_gen < target && !state.shutdown {
            state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        match state.last_error.take() {
            Some(err) => Err(SessionError::Autosave(err)),
            None => Ok(()),
        }
    }
}

impl Drop for AutosaveWorker {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            state.flush_requested = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(
    project_dir: &Path,
    config: AutosaveConfig,
    shared: &Arc<(Mutex<WorkerState>, Condvar)>,
) {
    let (lock, cvar) = &**shared;

    loop {
        let snapshot = {
            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.pending.is_none() {
                    if state.shutdown {
                        return;
                    }
                    state.flush_requested = false;
                    state = cvar.wait(state).unwrap_or_else(|e| e.into_inner());
                    continue;
                }

                let now = Instant::now();
                let debounce_deadline = state.last_pending_at.map_or(now, |t| t + config.debounce);
                let max_deadline = state.first_pending_at.map_or(now, |t| t + config.max_delay);
                let deadline = debounce_deadline.min(max_deadline);

                if state.flush_requested || state.shutdown || now >= deadline {
                    state.first_pending_at = None;
                    state.last_pending_at = None;
                    state.flush_requested = false;
                    let taken = state.pending.take();
                    state.writing = taken.is_some();
                    break taken;
                }

                let wait_for = deadline.saturating_duration_since(now);
                let (next_state, _) = cvar
                    .wait_timeout(state, wait_for)
                    .unwrap_or_else(|e| e.into_inner());
                state = next_state;
            }
        };

        if let Some(snap) = snapshot {
            let gen_id = snap.generation;
            let write_res = write_autosave_snapshot(project_dir, &snap);

            let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
            state.writing = false;
            state.flushed_gen = state.flushed_gen.max(gen_id);
            if let Err(err) = write_res {
                state.last_error = Some(err.to_string());
            }
            cvar.notify_all();
        }
    }
}

fn payload_hash(payload: &AutosavePayload) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(payload.map_toml.as_bytes());
    hasher.update(b"\0");
    hasher.update(payload.blocks_jsonl.as_bytes());
    hasher.update(b"\0");
    hasher.update(payload.objects_jsonl.as_bytes());
    hasher.update(b"\0");
    if let Some(history) = &payload.history_json {
        hasher.update(history.as_bytes());
    }
    for (name, content) in &payload.terrain_tiles {
        hasher.update(b"\0");
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&(content.len() as u64).to_le_bytes());
        hasher.update(content.as_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

pub fn write_autosave_snapshot(
    project_dir: &Path,
    snapshot: &AutosaveSnapshot,
) -> Result<(), SessionError> {
    let autosave_root = project_dir.join(LOCAL_DIR).join(AUTOSAVE_DIR);
    // Keep background autosave strictly O(current map size) so deep undo stacks
    // can never delay crash protection past the 1s bound.
    let files =
        serialize_project_files(&snapshot.metadata, &snapshot.history, &autosave_root, false)?;

    let mut terrain_tiles = BTreeMap::new();
    for (name, bytes) in files.terrain_tiles {
        let text = String::from_utf8(bytes)
            .map_err(|e| SessionError::Autosave(format!("non-utf8 terrain tile `{name}`: {e}")))?;
        terrain_tiles.insert(name, text);
    }

    let payload = AutosavePayload {
        map_toml: String::from_utf8(files.map_toml)
            .map_err(|e| SessionError::Autosave(format!("non-utf8 map.toml: {e}")))?,
        blocks_jsonl: String::from_utf8(files.blocks_jsonl)
            .map_err(|e| SessionError::Autosave(format!("non-utf8 blocks.jsonl: {e}")))?,
        objects_jsonl: String::from_utf8(files.objects_jsonl)
            .map_err(|e| SessionError::Autosave(format!("non-utf8 objects.jsonl: {e}")))?,
        history_json: match files.history_json {
            Some(bytes) => Some(
                String::from_utf8(bytes)
                    .map_err(|e| SessionError::Autosave(format!("non-utf8 history.json: {e}")))?,
            ),
            None => None,
        },
        terrain_tiles,
    };
    let hash = payload_hash(&payload);

    let envelope = AutosaveEnvelope {
        format_version: PROJECT_FORMAT_VERSION,
        generation: snapshot.generation,
        history_seq: snapshot.history.next_seq(),
        ever_issued_ids: snapshot.history.ever_issued_ids().into_iter().collect(),
        saved_unix_ms: unix_now_ms(),
        dirty_since_save: snapshot.dirty_since_save,
        baseline_checksum: snapshot.baseline_checksum.clone(),
        payload_blake3: hash,
        payload,
    };

    let mut bytes = serde_json::to_vec(&envelope)
        .map_err(|e| SessionError::Autosave(format!("serialize autosave snapshot: {e}")))?;
    bytes.push(b'\n');

    atomic_write_bytes(&autosave_root.join(SNAPSHOT_FILE), &bytes)?;
    Ok(())
}

/// Loads and cryptographically validates the atomic autosave snapshot if present.
/// Any truncated/corrupt snapshot is ignored cleanly so opening the project never fails.
pub fn load_valid_autosave(project_dir: &Path) -> Option<RecoveredAutosave> {
    let autosave_root = project_dir.join(LOCAL_DIR).join(AUTOSAVE_DIR);
    let snapshot_path = autosave_root.join(SNAPSHOT_FILE);
    let bytes = fs::read(&snapshot_path).ok()?;
    let envelope: AutosaveEnvelope = serde_json::from_slice(&bytes).ok()?;
    if envelope.format_version != PROJECT_FORMAT_VERSION {
        return None;
    }
    if payload_hash(&envelope.payload) != envelope.payload_blake3 {
        return None;
    }

    let metadata: ProjectMetadata = toml::from_str(&envelope.payload.map_toml).ok()?;
    metadata.validate(&autosave_root.join(MAP_TOML_FILE)).ok()?;

    let load_tile = |tile_name: &str, ctx_path: &Path| -> Result<DisplacementGrid, SessionError> {
        validate_disp_tile_filename(tile_name, ctx_path)?;
        let raw = envelope
            .payload
            .terrain_tiles
            .get(tile_name)
            .ok_or_else(|| SessionError::Autosave(format!("missing terrain tile `{tile_name}`")))?;
        serde_json::from_str(raw)
            .map_err(|e| SessionError::Autosave(format!("invalid terrain tile `{tile_name}`: {e}")))
    };
    let blocks_path = autosave_root.join(BLOCKS_JSONL_FILE);
    let objects_path = autosave_root.join(OBJECTS_JSONL_FILE);
    let blocks =
        parse_blocks_jsonl_with_tiles(&envelope.payload.blocks_jsonl, &blocks_path, &mut |t| {
            load_tile(t, &blocks_path)
        })
        .ok()?;
    let entities =
        parse_objects_jsonl_with_tiles(&envelope.payload.objects_jsonl, &objects_path, &mut |t| {
            load_tile(t, &objects_path)
        })
        .ok()?;

    let expected_map = Map {
        world_properties: metadata.world_properties.clone(),
        blocks,
        entities,
        visgroups: metadata.visgroups.clone(),
        vmf_extra: metadata.vmf_extra.clone(),
    };

    let history = if let Some(history_str) = &envelope.payload.history_json {
        let parsed: History = serde_json::from_str(history_str).ok()?;
        if omni_commands::canonical_map_hash(&expected_map)
            != omni_commands::canonical_map_hash(parsed.map())
        {
            return None;
        }
        parsed
    } else {
        History::from_recovered_map(
            expected_map,
            envelope.history_seq,
            envelope.ever_issued_ids.into_iter().collect(),
        )
    };

    Some(RecoveredAutosave {
        generation: envelope.generation,
        metadata,
        history,
        dirty_since_save: envelope.dirty_since_save,
        baseline_checksum: envelope.baseline_checksum,
    })
}

/// Removes any stale autosave snapshot after an explicit committed `save()`.
pub fn clear_autosave(project_dir: &Path) {
    let snapshot_path = project_dir
        .join(LOCAL_DIR)
        .join(AUTOSAVE_DIR)
        .join(SNAPSHOT_FILE);
    let _ = fs::remove_file(snapshot_path);
}
