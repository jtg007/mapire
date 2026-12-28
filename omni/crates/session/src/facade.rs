use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use omni_commands::{Command, History};
use omni_map::{Aabb, Block, Entity, Map};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::chalk_81::{ChalkAuthor, ChalkKind, ChalkMarker};
use crate::command_hints::explain_command_error;
use crate::describe::expected_command_shape;
use crate::error::SessionError;
use crate::facade_find::{add_connections, connection_matches, keep_near};
use crate::spatial_81_ops::FindMode;
use crate::storage::{MIN_SAFE_FOG_FARZ, ProjectMetadata};

const DEFAULT_FIND_LIMIT: usize = 20;
const MAX_FIND_LIMIT: usize = 50;

fn is_zero(v: &usize) -> bool {
    *v == 0
}

/// Concise axis-aligned bounding box DTO.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundsDto {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl From<Aabb> for BoundsDto {
    fn from(aabb: Aabb) -> Self {
        Self {
            min: [aabb.min.x, aabb.min.y, aabb.min.z],
            max: [aabb.max.x, aabb.max.y, aabb.max.z],
        }
    }
}

/// Concise summary returned by `Session::apply`, `apply_json`, `undo`, and `redo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplySummary {
    pub created_ids: Vec<String>,
    pub modified_ids: Vec<String>,
    pub deleted_ids: Vec<String>,
    pub undone: usize,
    pub redone: usize,
    pub undo_depth: usize,
    pub redo_depth: usize,
    pub selection: Vec<String>,
}

/// Compact map overview returned by `Session::overview` (matches MCP `overview` tool).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapOverview {
    pub map_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_dir: Option<String>,
    pub dirty: bool,
    pub recovered_from_autosave: bool,
    pub blocks: usize,
    pub entities: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<BoundsDto>,
    pub warnings: Vec<String>,
    pub selection: Vec<String>,
    pub undo_depth: usize,
    pub redo_depth: usize,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub chalk_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub chalk_markers: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindKind {
    Block,
    Entity,
    Chalk,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FindQuery {
    #[serde(default)]
    pub mode: FindMode,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default, alias = "query")]
    pub q: Option<String>,
    #[serde(default)]
    pub kind: Option<FindKind>,
    #[serde(default)]
    pub limit: Option<usize>,
    #[serde(default)]
    pub offset: Option<usize>,
    #[serde(default)]
    pub from: Option<[f64; 3]>,
    #[serde(default)]
    pub dir: Option<[f64; 3]>,
    #[serde(default)]
    pub to: Option<[f64; 3]>,
    #[serde(default)]
    pub at: Option<Vec<f64>>,
    #[serde(default)]
    pub max_dist: Option<f64>,
    #[serde(default)]
    pub include_tools: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindItem {
    pub id: String,
    pub kind: FindKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub classname: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_pos: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<ChalkAuthor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chalk_kind: Option<ChalkKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bounds: Option<BoundsDto>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub face_count: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brush_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub materials: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub properties: BTreeMap<String, String>,
    /// Outgoing connections in the form `set_connections` takes: all with `id`, else those that
    /// match `q`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub connections: Vec<Value>,
    /// With `id`: `source.Output > Input` of the connections that lead here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub called_by: Vec<String>,
    /// Distance from `at` to the object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dist: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FindResult {
    pub items: Vec<FindItem>,
    pub total: usize,
    pub more: usize,
    pub selection: Vec<String>,
}

/// Parses a JSON value into a `Vec<Command>` with actionable per-command syntax hints on error.
///
/// Accepts:
/// - a JSON array of command objects `[ {...}, ... ]`
/// - a wrapper object `{ "commands": [ ... ] }`
/// - a single command object `{ "cmd": "..." }`
pub(crate) fn extract_raw_command_items(value: &Value) -> Result<Vec<&Value>, SessionError> {
    match value {
        Value::Array(arr) => Ok(arr.iter().collect()),
        Value::Object(obj) => {
            if let Some(cmds) = obj.get("commands") {
                let Some(arr) = cmds.as_array() else {
                    return Err(SessionError::CommandJson {
                        index: None,
                        cmd: None,
                        message: "`commands` field must be a JSON array".to_owned(),
                        expected: Some(
                            r#"{"commands":[{"cmd":"room","origin":[0,0,0],"size":[384,256,160]}]}"#,
                        ),
                    });
                };
                Ok(arr.iter().collect())
            } else if obj.contains_key("cmd") {
                Ok(vec![value])
            } else {
                Err(SessionError::CommandJson {
                    index: None,
                    cmd: None,
                    message: "expected a JSON array of commands or an object with `cmd`".to_owned(),
                    expected: Some(
                        r#"[{"cmd":"room","name":"r1","origin":[0,0,0],"size":[384,256,160]}]"#,
                    ),
                })
            }
        }
        _ => Err(SessionError::CommandJson {
            index: None,
            cmd: None,
            message: "expected a JSON array of command objects".to_owned(),
            expected: Some(r#"[{"cmd":"room","name":"r1","origin":[0,0,0],"size":[384,256,160]}]"#),
        }),
    }
}

pub(crate) fn parse_indexed_commands(
    raw_items: &[(usize, &Value)],
) -> Result<Vec<Command>, SessionError> {
    let mut parsed = Vec::with_capacity(raw_items.len());
    for &(idx, item) in raw_items {
        let cmd_name = item.get("cmd").and_then(Value::as_str).map(str::to_owned);
        match serde_json::from_value::<Command>(item.clone()) {
            Ok(cmd) => parsed.push(cmd),
            Err(err) => {
                let (message, known) = explain_command_error(item, &err.to_string());
                let expected = cmd_name.as_deref().and_then(expected_command_shape);
                return Err(SessionError::CommandJson {
                    index: Some(idx),
                    cmd: cmd_name,
                    message,
                    expected: expected.filter(|_| known),
                });
            }
        }
    }
    Ok(parsed)
}

pub fn parse_commands_json(value: &Value) -> Result<Vec<Command>, SessionError> {
    let raw_items = extract_raw_command_items(value)?;
    let indexed: Vec<(usize, &Value)> = raw_items.into_iter().enumerate().collect();
    parse_indexed_commands(&indexed)
}

pub(crate) fn build_overview_with_chalk(
    project_dir: Option<&Path>,
    metadata: &ProjectMetadata,
    history: &History,
    selection: &BTreeSet<String>,
    dirty: bool,
    recovered_from_autosave: bool,
    chalk: &[ChalkMarker],
) -> MapOverview {
    let map = history.map();
    let map_name = project_dir
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .or_else(|| {
            metadata
                .imported_vmf
                .as_deref()
                .and_then(|s| Path::new(s).file_stem())
                .and_then(|n| n.to_str())
        })
        .map(str::to_owned)
        .unwrap_or_else(|| "untitled".to_owned());

    let (bounds, mut warnings) = compute_bounds_and_warnings(map);
    if !map.blocks.is_empty() && map.entities.is_empty() {
        warnings.push(
            "map has geometry but no entities (VBSP treats a map without entities as leaked; add a light)"
                .to_owned(),
        );
    }
    let map_unsafe_farz = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
        .find_map(|e| {
            e.properties
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("farz"))
                .and_then(|(_, v)| v.trim().parse::<f64>().ok())
                .filter(|&fz| fz < MIN_SAFE_FOG_FARZ)
        });
    if let Some(raw_fz) = map_unsafe_farz {
        warnings.push(format!(
            "env_fog_controller farz ({raw_fz}) is below minimum safe {MIN_SAFE_FOG_FARZ}"
        ));
    } else if metadata.fog.farz < MIN_SAFE_FOG_FARZ {
        warnings.push(format!(
            "fog.farz ({}) is below minimum safe {MIN_SAFE_FOG_FARZ}",
            metadata.fog.farz
        ));
    }

    let chalk_markers = chalk
        .iter()
        .take(4)
        .map(|m| {
            let lbl = if m.label.is_empty() {
                format!("{:?}", m.kind).to_ascii_lowercase()
            } else {
                m.label.clone()
            };
            format!("{}:{lbl}", m.id)
        })
        .collect();

    MapOverview {
        map_name,
        project_dir: project_dir.map(|p| p.display().to_string()),
        dirty,
        recovered_from_autosave,
        blocks: map.blocks.len(),
        entities: map.entities.len(),
        bounds,
        warnings,
        selection: selection.iter().cloned().collect(),
        undo_depth: history.undo_len(),
        redo_depth: history.redo_len(),
        chalk_count: chalk.len(),
        chalk_markers,
    }
}

pub(crate) fn run_find_with_chalk(
    map: &Map,
    selection: &BTreeSet<String>,
    chalk: &[ChalkMarker],
    query: &FindQuery,
) -> FindResult {
    let limit = query
        .limit
        .unwrap_or(DEFAULT_FIND_LIMIT)
        .clamp(1, MAX_FIND_LIMIT);
    let detailed = query.id.is_some();
    let id_filter = query.id.as_deref().map(str::trim);
    let text_filter = query.q.as_deref().map(|s| s.trim().to_ascii_lowercase());

    let mut matches = Vec::new();

    if query.kind.is_none() || query.kind == Some(FindKind::Block) {
        for block in &map.blocks {
            if matches_block(block, id_filter, text_filter.as_deref()) {
                matches.push(block_to_find_item(block, detailed));
            }
        }
    }

    if query.kind.is_none() || query.kind == Some(FindKind::Entity) {
        for entity in &map.entities {
            if matches_entity(entity, id_filter, text_filter.as_deref()) {
                let mut item = entity_to_find_item(entity, detailed);
                add_connections(&mut item, map, entity, text_filter.as_deref(), detailed);
                matches.push(item);
            }
        }
    }

    if query.kind.is_none() || query.kind == Some(FindKind::Chalk) {
        for marker in chalk {
            if matches_chalk(marker, id_filter, text_filter.as_deref()) {
                matches.push(chalk_to_find_item(marker));
            }
        }
    }

    keep_near(&mut matches, query);
    let total = matches.len();
    let offset = query.offset.unwrap_or(0).min(total);
    let mut page: Vec<FindItem> = matches.into_iter().skip(offset).take(limit).collect();
    let more = total.saturating_sub(offset + page.len());
    page.truncate(limit);

    FindResult {
        items: page,
        total,
        more,
        selection: selection.iter().cloned().collect(),
    }
}

fn matches_block(block: &Block, id_filter: Option<&str>, q: Option<&str>) -> bool {
    if let Some(target) = id_filter {
        return block.id == target || block.name.as_deref() == Some(target);
    }
    let Some(q) = q else {
        return true;
    };
    if q.is_empty() {
        return true;
    }
    block.id.to_ascii_lowercase().contains(q)
        || block
            .name
            .as_deref()
            .is_some_and(|n| n.to_ascii_lowercase().contains(q))
        || block
            .faces
            .iter()
            .any(|f| f.material.to_ascii_lowercase().contains(q))
}

fn matches_entity(entity: &Entity, id_filter: Option<&str>, q: Option<&str>) -> bool {
    if let Some(target) = id_filter {
        return entity.id == target || entity.name.as_deref() == Some(target);
    }
    let Some(q) = q else {
        return true;
    };
    if q.is_empty() {
        return true;
    }
    entity.id.to_ascii_lowercase().contains(q)
        || entity.classname.to_ascii_lowercase().contains(q)
        || entity
            .name
            .as_deref()
            .is_some_and(|n| n.to_ascii_lowercase().contains(q))
        || entity
            .properties
            .iter()
            .any(|(k, v)| k.to_ascii_lowercase().contains(q) || v.to_ascii_lowercase().contains(q))
        || entity.connections.iter().any(|c| connection_matches(c, q))
}

fn block_to_find_item(block: &Block, detailed: bool) -> FindItem {
    let bounds = block.bounds().ok().map(BoundsDto::from);
    let materials = if detailed {
        let unique: BTreeSet<&str> = block.faces.iter().map(|f| f.material.as_str()).collect();
        unique.into_iter().map(str::to_owned).collect()
    } else {
        Vec::new()
    };

    FindItem {
        id: block.id.clone(),
        kind: FindKind::Block,
        name: block.name.clone(),
        classname: None,
        origin: None,
        end_pos: None,
        label: None,
        author: None,
        chalk_kind: None,
        bounds,
        face_count: Some(block.faces.len()),
        brush_count: None,
        materials,
        properties: BTreeMap::new(),
        connections: Vec::new(),
        called_by: Vec::new(),
        dist: None,
    }
}

fn entity_to_find_item(entity: &Entity, detailed: bool) -> FindItem {
    let origin = entity.origin().map(|v| [v.x, v.y, v.z]);
    let bounds = entity_bounds(entity).map(BoundsDto::from);
    let brush_count = (!entity.blocks.is_empty()).then_some(entity.blocks.len());
    let properties = if detailed {
        entity.properties.clone()
    } else {
        BTreeMap::new()
    };

    FindItem {
        id: entity.id.clone(),
        kind: FindKind::Entity,
        name: entity.name.clone(),
        classname: Some(entity.classname.clone()),
        origin,
        end_pos: None,
        label: None,
        author: None,
        chalk_kind: None,
        bounds,
        face_count: None,
        brush_count,
        materials: Vec::new(),
        properties,
        connections: Vec::new(),
        called_by: Vec::new(),
        dist: None,
    }
}

fn matches_chalk(marker: &ChalkMarker, id_filter: Option<&str>, q: Option<&str>) -> bool {
    if let Some(target) = id_filter {
        return marker.id == target || (!marker.label.is_empty() && marker.label == target);
    }
    let Some(q) = q else {
        return true;
    };
    if q.is_empty() {
        return true;
    }
    let author = match marker.author {
        ChalkAuthor::Human => "human",
        ChalkAuthor::Agent => "agent",
    };
    let kind = match marker.kind {
        ChalkKind::Pin => "pin",
        ChalkKind::Box => "box",
        ChalkKind::Arrow => "arrow",
    };
    marker.id.to_ascii_lowercase().contains(q)
        || marker.label.to_ascii_lowercase().contains(q)
        || author.contains(q)
        || kind.contains(q)
}

fn chalk_to_find_item(marker: &ChalkMarker) -> FindItem {
    FindItem {
        id: marker.id.clone(),
        kind: FindKind::Chalk,
        name: (!marker.label.is_empty()).then(|| marker.label.clone()),
        classname: None,
        origin: Some(marker.pos),
        end_pos: marker.end_pos,
        label: (!marker.label.is_empty()).then(|| marker.label.clone()),
        author: Some(marker.author),
        chalk_kind: Some(marker.kind),
        bounds: None,
        face_count: None,
        brush_count: None,
        materials: Vec::new(),
        properties: BTreeMap::new(),
        connections: Vec::new(),
        called_by: Vec::new(),
        dist: None,
    }
}

fn merge_aabb(acc: Option<Aabb>, next: Aabb) -> Option<Aabb> {
    Some(match acc {
        Some(cur) => Aabb {
            min: cur.min.min(next.min),
            max: cur.max.max(next.max),
        },
        None => next,
    })
}

fn entity_bounds(entity: &Entity) -> Option<Aabb> {
    let mut acc: Option<Aabb> = None;
    for block in &entity.blocks {
        if let Ok(b) = block.bounds() {
            acc = merge_aabb(acc, b);
        }
    }
    acc
}

fn compute_bounds_and_warnings(map: &Map) -> (Option<BoundsDto>, Vec<String>) {
    let mut bounds: Option<Aabb> = None;
    let mut warnings = Vec::new();
    let mut invalid_blocks = 0usize;

    for block in &map.blocks {
        match block.bounds() {
            Ok(b) => {
                bounds = merge_aabb(bounds, b);
            }
            Err(_) => {
                invalid_blocks += 1;
            }
        }
    }
    for entity in &map.entities {
        if let Some(b) = entity_bounds(entity) {
            bounds = merge_aabb(bounds, b);
        } else if let Some(origin) = entity.origin() {
            let point_box = Aabb {
                min: origin,
                max: origin,
            };
            bounds = merge_aabb(bounds, point_box);
        }
    }

    if invalid_blocks > 0 {
        warnings.push(format!("{invalid_blocks} block(s) have invalid geometry"));
    }

    (bounds.map(BoundsDto::from), warnings)
}
