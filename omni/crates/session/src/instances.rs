//! `func_instance` creation, in-place subtree editing, preview edges, and collapse operations.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_commands::{Command, History, PositionSpec};
use omni_map::{Entity, InstanceFixupStyle, Map, transform_subtree};
use omni_source::{read_vmf, write_vmf};

use crate::atomic::canonicalize_for_compare;
use crate::error::SessionError;
use crate::facade::ApplySummary;
use crate::instances_support::{
    MAX_PREVIEW_EDGES, POINT_ENTITY_HALF_EXTENT, allocate_unique_vmf_path, apply_replace_vars,
    confined_existing_file, extract_and_center_selection, extract_replace_vars, find_func_instance,
    get_prop_ci, instance_transform_params, normalize_rel_vmf_path, push_block_edges,
    push_box_edges, slugify_filename,
};
use crate::session::Session;
use crate::user_prefabs::BookmarkRebaseSync;

const INSTANCES_DIR_NAME: &str = "instances";

static INSTANCE_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Saved parent editing context pushed when entering a `func_instance` in-place.
pub(crate) struct InstanceEditFrame {
    pub(crate) history: History,
    pub(crate) bookmark_rebase_sync: BookmarkRebaseSync,
    pub(crate) selection: BTreeSet<String>,
    pub(crate) hidden_ids: BTreeSet<String>,
    pub(crate) dirty: bool,
    pub(crate) _instance_entity_id: String,
    pub(crate) instance_file_path: PathBuf,
    pub(crate) display_label: String,
}

impl Session {
    /// Returns `true` when editing inside a `func_instance` sub-map.
    pub fn is_editing_instance(&self) -> bool {
        !self.instance_stack.is_empty()
    }

    /// Returns the nested instance display-label breadcrumb from outermost to innermost.
    pub fn instance_edit_breadcrumb(&self) -> Vec<String> {
        self.instance_stack
            .iter()
            .map(|frame| frame.display_label.clone())
            .collect()
    }

    /// Monotonic counter bumped whenever an instance is created, exited, or collapsed.
    pub const fn instance_gen(&self) -> u64 {
        self.instance_gen
    }

    /// Resolves the base directory for `instances/` and `prefabs/`:
    /// prefers `project_dir`, then parent of `source_vmf`, else a lazily created session temp dir.
    pub fn resolve_instance_base_dir(&self) -> PathBuf {
        if let Some(dir) = self.project_dir() {
            return dir.to_path_buf();
        }
        if let Some(parent) = self
            .source_vmf()
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
        {
            return parent.to_path_buf();
        }
        self.instance_root
            .get_or_init(|| {
                let seq = INSTANCE_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
                let dir = std::env::temp_dir()
                    .join(format!("omni-instances-{}-{seq}", std::process::id()));
                let _ = fs::create_dir_all(&dir);
                dir
            })
            .clone()
    }

    /// Extracts the current selection into a centered `.vmf` under `<base>/instances/` and replaces
    /// it with one `func_instance` entity in a single undoable step.
    pub fn create_func_instance_from_selection(
        &mut self,
        name: &str,
        fixup_style: InstanceFixupStyle,
    ) -> Result<(String, PathBuf), SessionError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(SessionError::InvalidConfig(
                "func_instance name must not be empty".to_owned(),
            ));
        }

        let (sub_blocks, sub_entities, pivot) = extract_and_center_selection(self)?;
        let selected_ids: Vec<String> = sub_blocks
            .iter()
            .map(|b| b.id.clone())
            .chain(sub_entities.iter().map(|e| e.id.clone()))
            .collect();

        let base_dir = self.resolve_instance_base_dir();
        let instances_dir = base_dir.join(INSTANCES_DIR_NAME);
        let slug = slugify_filename(trimmed, "instance");
        let abs_path = allocate_unique_vmf_path(&instances_dir, &slug);
        let file_name = abs_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("instance.vmf");
        let rel_vmf = format!("{INSTANCES_DIR_NAME}/{file_name}");

        let sub_map = Map {
            world_properties: BTreeMap::new(),
            blocks: sub_blocks,
            entities: sub_entities,
            visgroups: Vec::new(),
            vmf_extra: Default::default(),
        };
        write_vmf(&sub_map, &abs_path)?;

        let mut props = BTreeMap::new();
        props.insert("targetname".to_owned(), trimmed.to_owned());
        props.insert("file".to_owned(), rel_vmf);
        props.insert("angles".to_owned(), "0 0 0".to_owned());
        props.insert(
            "fixup_style".to_owned(),
            fixup_style.to_vmf_value().to_owned(),
        );

        let mut cmds: Vec<Command> = selected_ids
            .into_iter()
            .map(|target| Command::Delete { target })
            .collect();
        cmds.push(Command::Object {
            name: Some(trimmed.to_owned()),
            classname: "func_instance".to_owned(),
            origin: Some(PositionSpec::Absolute([pivot.x, pivot.y, pivot.z])),
            properties: props,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        });

        let summary = match self.apply(&cmds) {
            Ok(s) => s,
            Err(err) => {
                let _ = fs::remove_file(&abs_path);
                return Err(err);
            }
        };
        let entity_id = summary.created_ids.last().cloned().ok_or_else(|| {
            SessionError::InvalidConfig("func_instance creation produced no entity id".to_owned())
        })?;
        self.set_selection([entity_id.clone()]);
        self.instance_gen = self.instance_gen.wrapping_add(1);
        Ok((entity_id, abs_path))
    }

    /// Loads a `func_instance`'s `.vmf` and switches the active editing context onto it.
    pub fn enter_instance_edit(
        &mut self,
        instance_entity_id: &str,
    ) -> Result<PathBuf, SessionError> {
        let entity = find_func_instance(self.map(), instance_entity_id)?.clone();
        let raw_file = get_prop_ci(&entity.properties, "file")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                SessionError::InvalidConfig(format!(
                    "func_instance `{}` has no `file` property",
                    entity.id
                ))
            })?;
        let resolved_path = self.resolve_instance_file_path(raw_file)?;
        let sub_map = read_vmf(&resolved_path)?;

        let display_label = get_prop_ci(&entity.properties, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                entity
                    .name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| resolved_path.file_stem().and_then(|s| s.to_str()))
            .unwrap_or(instance_entity_id)
            .to_owned();

        let frame = InstanceEditFrame {
            history: std::mem::replace(&mut self.history, History::new(sub_map)),
            bookmark_rebase_sync: std::mem::take(&mut self.bookmark_rebase_sync),
            selection: std::mem::take(&mut self.selection),
            hidden_ids: std::mem::take(&mut self.hidden_ids),
            dirty: std::mem::replace(&mut self.dirty, false),
            _instance_entity_id: entity.id,
            instance_file_path: resolved_path.clone(),
            display_label,
        };
        self.instance_stack.push(frame);
        self.bump_revision();
        Ok(resolved_path)
    }

    /// Exits the innermost in-place instance edit, optionally saving changes atomically to disk.
    pub fn exit_instance_edit(&mut self, save: bool) -> Result<Option<PathBuf>, SessionError> {
        let frame = self.instance_stack.pop().ok_or_else(|| {
            SessionError::InvalidConfig("not currently editing a func_instance".to_owned())
        })?;
        if save && let Err(err) = write_vmf(self.history.map(), &frame.instance_file_path) {
            self.instance_stack.push(frame);
            return Err(err.into());
        }
        let saved_path = save.then_some(frame.instance_file_path);
        self.history = frame.history;
        self.bookmark_rebase_sync = frame.bookmark_rebase_sync;
        self.selection = frame.selection;
        self.hidden_ids = frame.hidden_ids;
        self.dirty = frame.dirty || save;
        self.instance_gen = self.instance_gen.wrapping_add(1);
        self.bump_revision();
        if save && !self.is_editing_instance() {
            self.schedule_autosave(true);
        }
        Ok(saved_path)
    }

    /// Reads, substitutes `replace01`..`replace16`, transforms, and applies name fixup for a
    /// `func_instance` entity without mutating the active session.
    pub fn resolve_instance_subtree(&self, instance_entity_id: &str) -> Result<Map, SessionError> {
        let (entity, mut sub_map) = self.load_substituted_instance(instance_entity_id)?;
        let (origin, angles_deg, fixup_prefix, fixup_style) = instance_transform_params(&entity);
        let (blocks, entities) = transform_subtree(
            &sub_map.blocks,
            &sub_map.entities,
            origin,
            angles_deg,
            fixup_prefix.as_deref(),
            fixup_style,
        );
        sub_map.blocks = blocks;
        sub_map.entities = entities;
        Ok(sub_map)
    }

    /// Collects wireframe preview edges across all `func_instance` entities (capped at 8,000).
    pub fn collect_instance_preview_edges(&self) -> Vec<([f64; 3], [f64; 3])> {
        let mut edges = Vec::new();
        for entity in &self.map().entities {
            if edges.len() >= MAX_PREVIEW_EDGES {
                break;
            }
            if !entity.classname.eq_ignore_ascii_case("func_instance") {
                continue;
            }
            let Ok(subtree) = self.resolve_instance_subtree(&entity.id) else {
                continue;
            };
            for block in &subtree.blocks {
                push_block_edges(block, &mut edges);
                if edges.len() >= MAX_PREVIEW_EDGES {
                    break;
                }
            }
            for sub_ent in &subtree.entities {
                if edges.len() >= MAX_PREVIEW_EDGES {
                    break;
                }
                if !sub_ent.blocks.is_empty() {
                    for block in &sub_ent.blocks {
                        push_block_edges(block, &mut edges);
                        if edges.len() >= MAX_PREVIEW_EDGES {
                            break;
                        }
                    }
                } else if let Some(origin) = sub_ent.origin() {
                    push_box_edges(origin, POINT_ENTITY_HALF_EXTENT, &mut edges);
                }
            }
        }
        edges.truncate(MAX_PREVIEW_EDGES);
        edges
    }

    /// Expands a `func_instance` into concrete world geometry and entities with name fixup in one
    /// atomic undo step.
    pub fn collapse_func_instance(
        &mut self,
        instance_entity_id: &str,
    ) -> Result<ApplySummary, SessionError> {
        let (entity, sub_map) = self.load_substituted_instance(instance_entity_id)?;
        let (origin, angles_deg, fixup_prefix, fixup_style) = instance_transform_params(&entity);
        let cmds = [
            Command::Delete { target: entity.id },
            Command::StampSubtree {
                blocks: sub_map.blocks,
                entities: sub_map.entities,
                origin: origin.to_array(),
                angles_deg: angles_deg.to_array(),
                auto_number_names: true,
                fixup_prefix,
                fixup_style: Some(fixup_style),
            },
        ];
        let summary = self.apply(&cmds)?;
        self.instance_gen = self.instance_gen.wrapping_add(1);
        Ok(summary)
    }

    fn load_substituted_instance(
        &self,
        instance_entity_id: &str,
    ) -> Result<(Entity, Map), SessionError> {
        let entity = find_func_instance(self.map(), instance_entity_id)?.clone();
        let raw_file = get_prop_ci(&entity.properties, "file")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                SessionError::InvalidConfig(format!(
                    "func_instance `{}` has no `file` property",
                    entity.id
                ))
            })?;
        let resolved_path = self.resolve_instance_file_path(raw_file)?;
        let mut sub_map = read_vmf(&resolved_path)?;
        let replacements = extract_replace_vars(&entity.properties);
        if !replacements.is_empty() {
            apply_replace_vars(&mut sub_map.entities, &replacements);
        }
        Ok((entity, sub_map))
    }

    fn resolve_instance_file_path(&self, raw_file: &str) -> Result<PathBuf, SessionError> {
        let base_canon = canonicalize_for_compare(&self.resolve_instance_base_dir());
        let direct = Path::new(raw_file);
        if direct.is_absolute() {
            return confined_existing_file(direct, &base_canon, raw_file);
        }
        let rel = normalize_rel_vmf_path(raw_file);
        if let Some(frame_parent) = self
            .instance_stack
            .last()
            .and_then(|f| f.instance_file_path.parent())
        {
            let nested = frame_parent.join(&rel);
            let nested_canon = canonicalize_for_compare(&nested);
            if !nested_canon.starts_with(&base_canon) {
                return Err(SessionError::InvalidConfig(format!(
                    "func_instance path `{raw_file}` escapes base directory `{}`",
                    base_canon.display()
                )));
            }
            if nested_canon.is_file() {
                return Ok(nested_canon);
            }
        }
        confined_existing_file(&base_canon.join(&rel), &base_canon, raw_file)
    }
}
