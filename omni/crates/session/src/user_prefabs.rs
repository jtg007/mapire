//! User structure prefabs (`.vmf` library under `<base>/prefabs`) and camera bookmarks.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use omni_commands::Command;
use omni_map::Map;
use omni_source::{read_vmf, write_vmf};
use serde::{Deserialize, Serialize};

use crate::atomic::atomic_write_bytes;
use crate::error::SessionError;
use crate::facade::ApplySummary;
use crate::instances_support::{extract_and_center_selection, slugify_filename};
use crate::session::Session;
use crate::storage::LOCAL_DIR;

const PREFABS_DIR_NAME: &str = "prefabs";
const BOOKMARKS_FILE: &str = "bookmarks.json";
const MAX_CAMERA_BOOKMARKS: usize = 16;

/// Metadata summary for a user-saved `.vmf` structure prefab.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserPrefabEntry {
    pub name: String,
    pub path: PathBuf,
    pub blocks: usize,
    pub entities: usize,
}

/// Saved viewport camera position and orientation persisted in `<project_dir>/.local/bookmarks.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraBookmark {
    pub name: String,
    pub position: [f64; 3],
    pub yaw_deg: f64,
    pub pitch_deg: f64,
}

impl Session {
    /// Centers the current selection around its grid-snapped centroid and writes it atomically to
    /// `<prefabs_dir>/<slug>.vmf`.
    pub fn save_selection_as_prefab(
        &self,
        name: &str,
        dir_override: Option<&Path>,
    ) -> Result<UserPrefabEntry, SessionError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(SessionError::InvalidConfig(
                "prefab name must not be empty".to_owned(),
            ));
        }
        let (blocks, entities, _pivot) = extract_and_center_selection(self)?;
        let block_count = blocks.len();
        let entity_count = entities.len();
        let prefabs_dir = self.resolve_prefabs_dir(dir_override);
        let slug = slugify_filename(trimmed, "prefab");
        let path = prefabs_dir.join(format!("{slug}.vmf"));

        let sub_map = Map {
            world_properties: BTreeMap::new(),
            blocks,
            entities,
            visgroups: Vec::new(),
            vmf_extra: Default::default(),
        };
        write_vmf(&sub_map, &path)?;

        Ok(UserPrefabEntry {
            name: trimmed.to_owned(),
            path,
            blocks: block_count,
            entities: entity_count,
        })
    }

    /// Lists readable `.vmf` prefabs in `dir_override` (or `<base>/prefabs`), sorted by name.
    pub fn list_user_prefabs(&self, dir_override: Option<&Path>) -> Vec<UserPrefabEntry> {
        let dir = self.resolve_prefabs_dir(dir_override);
        let Ok(entries) = fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let is_vmf = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("vmf"));
            if !is_vmf || !path.is_file() {
                continue;
            }
            let Ok(map) = read_vmf(&path) else {
                continue;
            };
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("prefab")
                .to_owned();
            out.push(UserPrefabEntry {
                name,
                path,
                blocks: map.blocks.len(),
                entities: map.entities.len(),
            });
        }
        out.sort_by(|a, b| {
            a.name
                .to_ascii_lowercase()
                .cmp(&b.name.to_ascii_lowercase())
                .then_with(|| a.path.cmp(&b.path))
        });
        out
    }

    /// Reads a prefab `.vmf` and stamps it at `origin`/`yaw_deg` with unique `targetname`
    /// renumbering in one atomic undo step.
    pub fn place_user_prefab(
        &mut self,
        path: &Path,
        origin: [f64; 3],
        yaw_deg: f64,
    ) -> Result<ApplySummary, SessionError> {
        let sub_map = read_vmf(path)?;
        self.apply(&[Command::StampSubtree {
            blocks: sub_map.blocks,
            entities: sub_map.entities,
            origin,
            angles_deg: [0.0, yaw_deg, 0.0],
            auto_number_names: true,
            fixup_prefix: None,
            fixup_style: None,
        }])
    }

    /// Returns all saved viewport camera bookmarks for this session.
    pub fn camera_bookmarks(&self) -> &[CameraBookmark] {
        &self.camera_bookmarks
    }

    /// Inserts or overwrites (case-insensitively by name) a camera bookmark, capping storage at
    /// 16 entries, persisting immediately when a project directory exists, and bumping revision.
    pub fn add_camera_bookmark(&mut self, mut bm: CameraBookmark) {
        bm.name = bm.name.trim().to_owned();
        if bm.name.is_empty()
            || !bm.position.iter().all(|v| v.is_finite())
            || !bm.yaw_deg.is_finite()
            || !bm.pitch_deg.is_finite()
        {
            return;
        }
        if let Some(existing) = self
            .camera_bookmarks
            .iter_mut()
            .find(|entry| entry.name.eq_ignore_ascii_case(&bm.name))
        {
            *existing = bm;
        } else {
            if self.camera_bookmarks.len() >= MAX_CAMERA_BOOKMARKS {
                self.camera_bookmarks.remove(0);
            }
            self.camera_bookmarks.push(bm);
        }
        persist_camera_bookmarks(self.project_dir(), &self.camera_bookmarks);
        self.bump_revision();
    }

    /// Removes the camera bookmark at `idx` if present, persisting immediately and bumping revision.
    pub fn remove_camera_bookmark(&mut self, idx: usize) -> Option<CameraBookmark> {
        if idx >= self.camera_bookmarks.len() {
            return None;
        }
        let removed = self.camera_bookmarks.remove(idx);
        persist_camera_bookmarks(self.project_dir(), &self.camera_bookmarks);
        self.bump_revision();
        Some(removed)
    }

    fn resolve_prefabs_dir(&self, dir_override: Option<&Path>) -> PathBuf {
        dir_override
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.resolve_instance_base_dir().join(PREFABS_DIR_NAME))
    }
}

pub(crate) fn load_camera_bookmarks(project_dir: &Path) -> Vec<CameraBookmark> {
    let path = project_dir.join(LOCAL_DIR).join(BOOKMARKS_FILE);
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    let Ok(mut bookmarks) = serde_json::from_slice::<Vec<CameraBookmark>>(&bytes) else {
        return Vec::new();
    };
    bookmarks.truncate(MAX_CAMERA_BOOKMARKS);
    bookmarks
}

pub(crate) fn persist_camera_bookmarks(project_dir: Option<&Path>, bookmarks: &[CameraBookmark]) {
    let Some(dir) = project_dir else {
        return;
    };
    let path = dir.join(LOCAL_DIR).join(BOOKMARKS_FILE);
    let Ok(mut bytes) = serde_json::to_vec_pretty(bookmarks) else {
        return;
    };
    bytes.push(b'\n');
    let _ = atomic_write_bytes(&path, &bytes);
}

/// Tracks per-undo-step camera-bookmark translation deltas synchronized with `History`.
#[derive(Debug, Clone, Default)]
pub(crate) struct BookmarkRebaseSync {
    undo_deltas: Vec<[f64; 3]>,
    redo_deltas: Vec<[f64; 3]>,
}

impl BookmarkRebaseSync {
    pub(crate) fn apply_for_commands(&mut self, commands: &[Command]) -> [f64; 3] {
        if commands.is_empty() {
            return [0.0; 3];
        }
        let has_history_nav = commands
            .iter()
            .any(|c| matches!(c, Command::Undo { .. } | Command::Redo { .. }));
        if !has_history_nav {
            let mut batch_delta = [0.0; 3];
            for cmd in commands {
                if let Command::RebaseMap(spec) = cmd {
                    batch_delta = add3(batch_delta, spec.delta_hu);
                }
            }
            self.undo_deltas.push(batch_delta);
            self.redo_deltas.clear();
            return batch_delta;
        }

        let mut total = [0.0; 3];
        for cmd in commands {
            match cmd {
                Command::Undo { steps } => {
                    for _ in 0..*steps {
                        let d = self.undo_deltas.pop().unwrap_or([0.0; 3]);
                        self.redo_deltas.push(d);
                        total = sub3(total, d);
                    }
                }
                Command::Redo { steps } => {
                    for _ in 0..*steps {
                        let d = self.redo_deltas.pop().unwrap_or([0.0; 3]);
                        self.undo_deltas.push(d);
                        total = add3(total, d);
                    }
                }
                Command::RebaseMap(spec) => {
                    let d = spec.delta_hu;
                    self.undo_deltas.push(d);
                    self.redo_deltas.clear();
                    total = add3(total, d);
                }
                _ => {
                    self.undo_deltas.push([0.0; 3]);
                    self.redo_deltas.clear();
                }
            }
        }
        total
    }
}

pub(crate) fn translate_camera_bookmarks(
    project_dir: Option<&Path>,
    bookmarks: &mut [CameraBookmark],
    delta: [f64; 3],
) -> bool {
    if bookmarks.is_empty()
        || !delta.iter().all(|v| v.is_finite())
        || delta.iter().all(|v| v.abs() < 1e-12)
    {
        return false;
    }
    for bm in bookmarks.iter_mut() {
        for (i, d) in delta.iter().enumerate() {
            let next = bm.position[i] + d;
            bm.position[i] = if next == 0.0 { 0.0 } else { next };
        }
    }
    persist_camera_bookmarks(project_dir, bookmarks);
    true
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
