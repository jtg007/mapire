//! Per-tile `terrain/*.disp.json` displacement persistence and legacy `dispinfo_raw` migration.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use omni_map::{
    Block, DisplacementGrid, EditorMeta, Entity, Face, IoConnection, Plane, UvAxis,
    parse_dispinfo_vmf,
};
use serde::{Deserialize, Serialize};

use crate::error::SessionError;
use crate::storage::{normalize_block, normalize_entity};
use crate::storage_meta::{BLOCKS_JSONL_FILE, OBJECTS_JSONL_FILE};

pub(crate) const DISP_TILE_SUFFIX: &str = ".disp.json";
const MAX_SAFE_STEM_LEN: usize = 128;

/// Returns the canonical safe tile filename `<sanitized_block_id>_f<face_idx>.disp.json`.
pub(crate) fn disp_tile_filename(block_id: &str, face_idx: usize) -> String {
    let mut sanitized = String::with_capacity(block_id.len());
    let mut clean = !block_id.is_empty();
    for ch in block_id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            sanitized.push(ch);
        } else {
            sanitized.push('_');
            clean = false;
        }
    }
    if !clean || sanitized.len() > MAX_SAFE_STEM_LEN {
        let short = &blake3::hash(block_id.as_bytes()).to_hex()[..8];
        sanitized.truncate(MAX_SAFE_STEM_LEN.saturating_sub(9));
        if sanitized.is_empty() {
            sanitized.push_str("blk");
        }
        format!("{sanitized}_{short}_f{face_idx}{DISP_TILE_SUFFIX}")
    } else {
        format!("{sanitized}_f{face_idx}{DISP_TILE_SUFFIX}")
    }
}

/// Returns `true` strictly for `[A-Za-z0-9_-]+.disp.json` filenames (zero path traversal).
pub(crate) fn is_safe_disp_tile_filename(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(DISP_TILE_SUFFIX) else {
        return false;
    };
    !stem.is_empty()
        && stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub(crate) fn validate_disp_tile_filename(name: &str, ctx_path: &Path) -> Result<(), SessionError> {
    if !is_safe_disp_tile_filename(name) {
        return Err(SessionError::InvalidFormat {
            path: ctx_path.to_path_buf(),
            detail: format!("unsafe displacement tile filename `{name}`"),
        });
    }
    Ok(())
}

/// Computes the canonical `blake3` digest over sorted `(filename, bytes)` terrain tile entries.
/// Returns `""` when `tiles` is empty for backward compatibility with pre-5.1a autosave baselines.
pub fn terrain_tiles_checksum(tiles: &BTreeMap<String, Vec<u8>>) -> String {
    if tiles.is_empty() {
        return String::new();
    }
    let mut hasher = blake3::Hasher::new();
    for (name, bytes) in tiles {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    hasher.finalize().to_hex().to_string()
}

#[derive(Serialize, Deserialize)]
struct DiskFace {
    plane: Plane,
    material: String,
    u_axis: UvAxis,
    v_axis: UvAxis,
    rotation: f64,
    lightmap_scale: u32,
    smoothing_groups: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    disp_tile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    displacement: Option<DisplacementGrid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dispinfo_raw: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vmf_side_id: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct DiskBlock {
    id: String,
    #[serde(default)]
    name: Option<String>,
    faces: Vec<DiskFace>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    visgroup_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vmf_solid_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    editor_meta: Option<EditorMeta>,
}

#[derive(Serialize, Deserialize)]
struct DiskEntity {
    id: String,
    #[serde(default)]
    name: Option<String>,
    classname: String,
    properties: BTreeMap<String, String>,
    blocks: Vec<DiskBlock>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    connections: Vec<IoConnection>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    visgroup_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vmf_entity_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    editor_meta: Option<EditorMeta>,
}

fn to_disk_block(
    block: Block,
    tiles: &mut BTreeMap<String, Vec<u8>>,
    path_hint: &Path,
) -> Result<DiskBlock, SessionError> {
    let id = block.id;
    let mut faces = Vec::with_capacity(block.faces.len());
    for (face_idx, face) in block.faces.into_iter().enumerate() {
        let disp_tile = if let Some(grid) = face.displacement {
            let filename = disp_tile_filename(&id, face_idx);
            validate_disp_tile_filename(&filename, path_hint)?;
            let mut bytes =
                serde_json::to_vec(grid.as_ref()).map_err(|e| SessionError::InvalidFormat {
                    path: path_hint.join(&filename),
                    detail: format!("serialize displacement tile `{filename}`: {e}"),
                })?;
            bytes.push(b'\n');
            if let Some(prev) = tiles.get(&filename)
                && prev != &bytes
            {
                return Err(SessionError::InvalidFormat {
                    path: path_hint.join(&filename),
                    detail: format!("displacement tile filename collision `{filename}`"),
                });
            }
            tiles.insert(filename.clone(), bytes);
            Some(filename)
        } else {
            None
        };
        faces.push(DiskFace {
            plane: face.plane,
            material: face.material,
            u_axis: face.u_axis,
            v_axis: face.v_axis,
            rotation: face.rotation,
            lightmap_scale: face.lightmap_scale,
            smoothing_groups: face.smoothing_groups,
            disp_tile,
            displacement: None,
            dispinfo_raw: None,
            vmf_side_id: face.vmf_side_id,
        });
    }
    Ok(DiskBlock {
        id,
        name: block.name,
        faces,
        visgroup_ids: block.visgroup_ids,
        vmf_solid_id: block.vmf_solid_id,
        editor_meta: block.editor_meta,
    })
}

pub(crate) fn serialize_blocks_with_tiles(
    blocks: &[Block],
    tiles: &mut BTreeMap<String, Vec<u8>>,
    path_hint: &Path,
) -> Result<Vec<u8>, SessionError> {
    let mut sorted: Vec<Block> = blocks.iter().map(normalize_block).collect();
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut out = Vec::with_capacity(sorted.len() * 512);
    for block in sorted {
        let id = block.id.clone();
        let disk = to_disk_block(block, tiles, path_hint)?;
        serde_json::to_writer(&mut out, &disk).map_err(|e| SessionError::InvalidFormat {
            path: path_hint.join(BLOCKS_JSONL_FILE),
            detail: format!("serialize block `{id}`: {e}"),
        })?;
        out.push(b'\n');
    }
    Ok(out)
}

pub(crate) fn serialize_objects_with_tiles(
    entities: &[Entity],
    tiles: &mut BTreeMap<String, Vec<u8>>,
    path_hint: &Path,
) -> Result<Vec<u8>, SessionError> {
    let mut sorted: Vec<Entity> = entities.iter().map(normalize_entity).collect();
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    let mut out = Vec::with_capacity(sorted.len() * 256);
    for entity in sorted {
        let id = entity.id.clone();
        let blocks = entity
            .blocks
            .into_iter()
            .map(|b| to_disk_block(b, tiles, path_hint))
            .collect::<Result<Vec<_>, _>>()?;
        let disk = DiskEntity {
            id: entity.id,
            name: entity.name,
            classname: entity.classname,
            properties: entity.properties,
            blocks,
            connections: entity.connections,
            visgroup_ids: entity.visgroup_ids,
            vmf_entity_id: entity.vmf_entity_id,
            editor_meta: entity.editor_meta,
        };
        serde_json::to_writer(&mut out, &disk).map_err(|e| SessionError::InvalidFormat {
            path: path_hint.join(OBJECTS_JSONL_FILE),
            detail: format!("serialize entity `{id}`: {e}"),
        })?;
        out.push(b'\n');
    }
    Ok(out)
}

fn from_disk_block(
    disk: DiskBlock,
    path: &Path,
    load_tile: &mut dyn FnMut(&str) -> Result<DisplacementGrid, SessionError>,
) -> Result<Block, SessionError> {
    let mut faces = Vec::with_capacity(disk.faces.len());
    for raw in disk.faces {
        let displacement = match (raw.disp_tile, raw.displacement, raw.dispinfo_raw) {
            (Some(tile), _, _) => {
                validate_disp_tile_filename(&tile, path)?;
                let grid = load_tile(&tile)?;
                validate_grid(&grid, path, &format!("tile `{tile}`"))?;
                Some(Arc::new(grid.normalized()))
            }
            (None, Some(grid), _) => {
                validate_grid(&grid, path, &format!("inline disp on `{}`", disk.id))?;
                Some(Arc::new(grid.normalized()))
            }
            (None, None, Some(legacy)) => {
                let grid =
                    parse_dispinfo_vmf(&legacy).map_err(|e| SessionError::InvalidFormat {
                        path: path.to_path_buf(),
                        detail: format!("invalid legacy dispinfo_raw on `{}`: {e}", disk.id),
                    })?;
                Some(Arc::new(grid.normalized()))
            }
            (None, None, None) => None,
        };
        faces.push(Face {
            plane: raw.plane,
            material: raw.material,
            u_axis: raw.u_axis,
            v_axis: raw.v_axis,
            rotation: raw.rotation,
            lightmap_scale: raw.lightmap_scale,
            smoothing_groups: raw.smoothing_groups,
            displacement,
            vmf_side_id: raw.vmf_side_id,
        });
    }
    Ok(normalize_block(&Block {
        id: disk.id,
        name: disk.name,
        faces,
        visgroup_ids: disk.visgroup_ids,
        vmf_solid_id: disk.vmf_solid_id,
        editor_meta: disk.editor_meta,
    }))
}

pub(crate) fn parse_blocks_jsonl_with_tiles(
    content: &str,
    path: &Path,
    load_tile: &mut dyn FnMut(&str) -> Result<DisplacementGrid, SessionError>,
) -> Result<Vec<Block>, SessionError> {
    parse_jsonl(content, path, "block", |disk: DiskBlock| {
        let id = disk.id.clone();
        Ok((id, from_disk_block(disk, path, load_tile)?))
    })
}

pub(crate) fn parse_objects_jsonl_with_tiles(
    content: &str,
    path: &Path,
    load_tile: &mut dyn FnMut(&str) -> Result<DisplacementGrid, SessionError>,
) -> Result<Vec<Entity>, SessionError> {
    parse_jsonl(content, path, "entity", |disk: DiskEntity| {
        let blocks = disk
            .blocks
            .into_iter()
            .map(|b| from_disk_block(b, path, load_tile))
            .collect::<Result<Vec<_>, _>>()?;
        let id = disk.id.clone();
        let ent = normalize_entity(&Entity {
            id: disk.id,
            name: disk.name,
            classname: disk.classname,
            properties: disk.properties,
            blocks,
            connections: disk.connections,
            visgroup_ids: disk.visgroup_ids,
            vmf_entity_id: disk.vmf_entity_id,
            editor_meta: disk.editor_meta,
        });
        Ok((id, ent))
    })
}

fn parse_jsonl<D: serde::de::DeserializeOwned, T>(
    content: &str,
    path: &Path,
    kind: &str,
    mut convert: impl FnMut(D) -> Result<(String, T), SessionError>,
) -> Result<Vec<T>, SessionError> {
    let mut items: Vec<(String, T)> = Vec::new();
    let mut seen_ids = BTreeSet::new();
    for (idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let disk: D = serde_json::from_str(line).map_err(|e| SessionError::InvalidFormat {
            path: path.to_path_buf(),
            detail: format!("line {}: {e}", idx + 1),
        })?;
        let (id, item) = convert(disk)?;
        if !seen_ids.insert(id.clone()) {
            return Err(SessionError::InvalidFormat {
                path: path.to_path_buf(),
                detail: format!("line {}: duplicate {kind} id `{id}`", idx + 1),
            });
        }
        items.push((id, item));
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(items.into_iter().map(|(_, item)| item).collect())
}

/// Loads a tile file from `terrain_dir`, recording its raw bytes into `loaded_tiles` for checksum.
pub(crate) fn load_tile_from_dir(
    terrain_dir: &Path,
    tile_name: &str,
    ctx_path: &Path,
    loaded_tiles: &mut BTreeMap<String, Vec<u8>>,
) -> Result<DisplacementGrid, SessionError> {
    validate_disp_tile_filename(tile_name, ctx_path)?;
    let tile_path = terrain_dir.join(tile_name);
    let bytes = if let Some(cached) = loaded_tiles.get(tile_name) {
        cached.clone()
    } else {
        let raw = fs::read(&tile_path).map_err(|e| SessionError::InvalidFormat {
            path: tile_path.clone(),
            detail: format!("read displacement tile `{tile_name}`: {e}"),
        })?;
        loaded_tiles.insert(tile_name.to_owned(), raw.clone());
        raw
    };
    serde_json::from_slice(&bytes).map_err(|e| SessionError::InvalidFormat {
        path: tile_path,
        detail: format!("parse displacement tile `{tile_name}`: {e}"),
    })
}

fn validate_grid(grid: &DisplacementGrid, path: &Path, label: &str) -> Result<(), SessionError> {
    grid.validate().map_err(|e| SessionError::InvalidFormat {
        path: path.to_path_buf(),
        detail: format!("invalid {label}: {e}"),
    })
}
