use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use glam::DVec3;
use omni_checks::normalize_structural_grid_hu;
use omni_commands::{History, canonical_map_hash};
use omni_map::{Block, Entity, Face, IoConnection, Map, Plane, UvAxis};
use serde::{Deserialize, Serialize};

use crate::atomic::atomic_write_bytes;
use crate::error::SessionError;
pub use crate::storage_meta::{
    BLOCKS_JSONL_FILE, DEFAULT_FOG_FARZ, DEFAULT_GRID_SIZE, DEFAULT_SKY, DEFAULT_TARGET_PLAYERS,
    FogSettings, HISTORY_JSON_FILE, LOCAL_DIR, MAP_TOML_FILE, MAX_TARGET_PLAYERS,
    MIN_SAFE_FOG_FARZ, MIN_TARGET_PLAYERS, OBJECTS_JSONL_FILE, PROJECT_FORMAT_VERSION,
    ProjectMetadata, TERRAIN_DIR, clamp_target_players, normalize_f64,
};
use crate::storage_terrain::{
    DISP_TILE_SUFFIX, load_tile_from_dir, parse_blocks_jsonl_with_tiles,
    parse_objects_jsonl_with_tiles, serialize_blocks_with_tiles, serialize_objects_with_tiles,
    terrain_tiles_checksum, validate_disp_tile_filename,
};

/// `blake3` hex digests of the canonical committed project files and referenced terrain tiles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedFilesChecksum {
    pub map_toml: String,
    pub blocks_jsonl: String,
    pub objects_jsonl: String,
    #[serde(default)]
    pub terrain_tiles: String,
}

/// Serialized bytes for all files in a project snapshot.
#[derive(Debug, Clone)]
pub struct SerializedProjectFiles {
    pub map_toml: Vec<u8>,
    pub blocks_jsonl: Vec<u8>,
    pub objects_jsonl: Vec<u8>,
    pub terrain_tiles: BTreeMap<String, Vec<u8>>,
    pub history_json: Option<Vec<u8>>,
}

impl SerializedProjectFiles {
    pub fn committed_checksum(&self) -> SavedFilesChecksum {
        SavedFilesChecksum {
            map_toml: blake3_hex(&self.map_toml),
            blocks_jsonl: blake3_hex(&self.blocks_jsonl),
            objects_jsonl: blake3_hex(&self.objects_jsonl),
            terrain_tiles: terrain_tiles_checksum(&self.terrain_tiles),
        }
    }
}

pub fn serialize_project_files(
    metadata: &ProjectMetadata,
    history: &History,
    path_hint: &Path,
    include_history: bool,
) -> Result<SerializedProjectFiles, SessionError> {
    let mut synced_meta = metadata.normalized();
    synced_meta.world_properties = history.map().world_properties.clone();
    synced_meta.visgroups = history.map().visgroups.clone();
    synced_meta.vmf_extra = history.map().vmf_extra.clone();
    synced_meta.validate(path_hint)?;

    let map_toml_str = serialize_metadata_toml(&synced_meta, path_hint)?;
    let mut terrain_tiles = BTreeMap::new();
    let blocks_jsonl =
        serialize_blocks_with_tiles(&history.map().blocks, &mut terrain_tiles, path_hint)?;
    let objects_jsonl =
        serialize_objects_with_tiles(&history.map().entities, &mut terrain_tiles, path_hint)?;
    let history_json = if include_history {
        Some(serialize_history_json(history, path_hint)?)
    } else {
        None
    };

    Ok(SerializedProjectFiles {
        map_toml: map_toml_str.into_bytes(),
        blocks_jsonl,
        objects_jsonl,
        terrain_tiles,
        history_json,
    })
}

pub fn write_project_files(
    project_dir: &Path,
    metadata: &ProjectMetadata,
    history: &History,
) -> Result<SavedFilesChecksum, SessionError> {
    fs::create_dir_all(project_dir).map_err(|e| {
        SessionError::io(format!("create project dir `{}`", project_dir.display()), e)
    })?;
    fs::create_dir_all(project_dir.join(TERRAIN_DIR)).map_err(|e| {
        SessionError::io(
            format!(
                "create terrain dir `{}`",
                project_dir.join(TERRAIN_DIR).display()
            ),
            e,
        )
    })?;
    fs::create_dir_all(project_dir.join(LOCAL_DIR)).map_err(|e| {
        SessionError::io(
            format!(
                "create local dir `{}`",
                project_dir.join(LOCAL_DIR).display()
            ),
            e,
        )
    })?;

    let include_history =
        history.undo_len() > 0 || history.redo_len() > 0 || history.next_seq() > 1;
    let files = serialize_project_files(metadata, history, project_dir, include_history)?;
    let terrain_dir = project_dir.join(TERRAIN_DIR);
    // Write new/changed tiles before committing JSONL references, then prune orphans last.
    write_changed_terrain_tiles(&terrain_dir, &files.terrain_tiles)?;
    atomic_write_bytes(&project_dir.join(MAP_TOML_FILE), &files.map_toml)?;
    atomic_write_bytes(&project_dir.join(BLOCKS_JSONL_FILE), &files.blocks_jsonl)?;
    atomic_write_bytes(&project_dir.join(OBJECTS_JSONL_FILE), &files.objects_jsonl)?;
    cleanup_orphaned_terrain_tiles(&terrain_dir, &files.terrain_tiles)?;
    let history_path = project_dir.join(LOCAL_DIR).join(HISTORY_JSON_FILE);
    if let Some(history_bytes) = &files.history_json {
        atomic_write_bytes(&history_path, history_bytes)?;
    } else {
        let _ = fs::remove_file(&history_path);
    }

    Ok(files.committed_checksum())
}

pub struct LoadedProjectFiles {
    pub metadata: ProjectMetadata,
    pub map: Map,
    pub history: Option<History>,
    pub checksum: SavedFilesChecksum,
}

pub fn read_project_files(project_dir: &Path) -> Result<LoadedProjectFiles, SessionError> {
    let map_toml_path = project_dir.join(MAP_TOML_FILE);
    let blocks_path = project_dir.join(BLOCKS_JSONL_FILE);
    let objects_path = project_dir.join(OBJECTS_JSONL_FILE);

    let map_toml_bytes = fs::read(&map_toml_path)
        .map_err(|e| SessionError::io(format!("read `{}`", map_toml_path.display()), e))?;
    let blocks_bytes = fs::read(&blocks_path)
        .map_err(|e| SessionError::io(format!("read `{}`", blocks_path.display()), e))?;
    let objects_bytes = fs::read(&objects_path)
        .map_err(|e| SessionError::io(format!("read `{}`", objects_path.display()), e))?;

    let map_toml_str =
        std::str::from_utf8(&map_toml_bytes).map_err(|e| SessionError::InvalidFormat {
            path: map_toml_path.clone(),
            detail: format!("invalid UTF-8: {e}"),
        })?;
    let blocks_str =
        std::str::from_utf8(&blocks_bytes).map_err(|e| SessionError::InvalidFormat {
            path: blocks_path.clone(),
            detail: format!("invalid UTF-8: {e}"),
        })?;
    let objects_str =
        std::str::from_utf8(&objects_bytes).map_err(|e| SessionError::InvalidFormat {
            path: objects_path.clone(),
            detail: format!("invalid UTF-8: {e}"),
        })?;

    let mut metadata: ProjectMetadata =
        toml::from_str(map_toml_str).map_err(|e| SessionError::InvalidFormat {
            path: map_toml_path.clone(),
            detail: format!("parse TOML: {e}"),
        })?;
    metadata.target_players = clamp_target_players(metadata.target_players);
    metadata.structural_grid_hu = normalize_structural_grid_hu(metadata.structural_grid_hu);
    metadata.validate(&map_toml_path)?;

    let terrain_dir = project_dir.join(TERRAIN_DIR);
    let mut loaded_tiles = BTreeMap::new();
    let blocks = parse_blocks_jsonl_with_tiles(blocks_str, &blocks_path, &mut |tile| {
        load_tile_from_dir(&terrain_dir, tile, &blocks_path, &mut loaded_tiles)
    })?;
    let entities = parse_objects_jsonl_with_tiles(objects_str, &objects_path, &mut |tile| {
        load_tile_from_dir(&terrain_dir, tile, &objects_path, &mut loaded_tiles)
    })?;

    let map = Map {
        world_properties: metadata.world_properties.clone(),
        blocks,
        entities,
        visgroups: metadata.visgroups.clone(),
        vmf_extra: metadata.vmf_extra.clone(),
    };

    let checksum = SavedFilesChecksum {
        map_toml: blake3_hex(&map_toml_bytes),
        blocks_jsonl: blake3_hex(&blocks_bytes),
        objects_jsonl: blake3_hex(&objects_bytes),
        terrain_tiles: terrain_tiles_checksum(&loaded_tiles),
    };

    let history_path = project_dir.join(LOCAL_DIR).join(HISTORY_JSON_FILE);
    let history = read_matching_history(&history_path, &map);

    Ok(LoadedProjectFiles {
        metadata,
        map,
        history,
        checksum,
    })
}

fn read_matching_history(history_path: &Path, committed_map: &Map) -> Option<History> {
    let bytes = fs::read(history_path).ok()?;
    let history: History = serde_json::from_slice(&bytes).ok()?;
    let committed_hash = canonical_map_hash(committed_map);
    let history_hash = canonical_map_hash(history.map());
    (committed_hash == history_hash).then_some(history)
}

pub fn serialize_metadata_toml(
    metadata: &ProjectMetadata,
    path_hint: &Path,
) -> Result<String, SessionError> {
    let raw = toml::to_string_pretty(&metadata.normalized()).map_err(|e| {
        SessionError::InvalidFormat {
            path: path_hint.join(MAP_TOML_FILE),
            detail: format!("serialize map.toml: {e}"),
        }
    })?;
    let normalized = raw.replace("\r\n", "\n");
    if normalized.ends_with('\n') {
        Ok(normalized)
    } else {
        Ok(format!("{normalized}\n"))
    }
}

pub fn serialize_history_json(
    history: &History,
    path_hint: &Path,
) -> Result<Vec<u8>, SessionError> {
    let mut out = serde_json::to_vec(history).map_err(|e| SessionError::InvalidFormat {
        path: path_hint.join(LOCAL_DIR).join(HISTORY_JSON_FILE),
        detail: format!("serialize history: {e}"),
    })?;
    out.push(b'\n');
    Ok(out)
}

fn write_changed_terrain_tiles(
    terrain_dir: &Path,
    tiles: &BTreeMap<String, Vec<u8>>,
) -> Result<(), SessionError> {
    for (filename, bytes) in tiles {
        validate_disp_tile_filename(filename, terrain_dir)?;
        let tile_path = terrain_dir.join(filename);
        if fs::read(&tile_path).ok().as_deref() == Some(bytes.as_slice()) {
            continue;
        }
        atomic_write_bytes(&tile_path, bytes)?;
    }
    Ok(())
}

fn cleanup_orphaned_terrain_tiles(
    terrain_dir: &Path,
    tiles: &BTreeMap<String, Vec<u8>>,
) -> Result<(), SessionError> {
    let entries = fs::read_dir(terrain_dir).map_err(|e| {
        SessionError::io(format!("read terrain dir `{}`", terrain_dir.display()), e)
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| {
            SessionError::io(format!("read entry in `{}`", terrain_dir.display()), e)
        })?;
        if !entry
            .file_type()
            .is_ok_and(|t| t.is_file() || t.is_symlink())
        {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.ends_with(DISP_TILE_SUFFIX) && !tiles.contains_key(&name) {
            let path = entry.path();
            fs::remove_file(&path).map_err(|e| {
                SessionError::io(format!("remove orphaned tile `{}`", path.display()), e)
            })?;
        }
    }
    Ok(())
}

pub fn blake3_hex(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn normalize_dvec3(v: DVec3) -> DVec3 {
    DVec3::new(normalize_f64(v.x), normalize_f64(v.y), normalize_f64(v.z))
}

fn normalize_uv(uv: &UvAxis) -> UvAxis {
    UvAxis {
        axis: normalize_dvec3(uv.axis),
        offset: normalize_f64(uv.offset),
        scale: normalize_f64(uv.scale),
    }
}

fn normalize_face(face: &Face) -> Face {
    Face {
        plane: Plane {
            normal: normalize_dvec3(face.plane.normal),
            distance: normalize_f64(face.plane.distance),
        },
        material: face.material.clone(),
        u_axis: normalize_uv(&face.u_axis),
        v_axis: normalize_uv(&face.v_axis),
        rotation: normalize_f64(face.rotation),
        lightmap_scale: face.lightmap_scale,
        smoothing_groups: face.smoothing_groups,
        displacement: face.displacement.as_ref().map(|d| Arc::new(d.normalized())),
        vmf_side_id: face.vmf_side_id,
    }
}

pub(crate) fn normalize_block(block: &Block) -> Block {
    Block {
        id: block.id.clone(),
        name: block.name.clone(),
        faces: block.faces.iter().map(normalize_face).collect(),
        visgroup_ids: block.visgroup_ids.clone(),
        vmf_solid_id: block.vmf_solid_id,
        editor_meta: block.editor_meta.clone().filter(|m| !m.is_empty()),
    }
}

fn normalize_connection(conn: &IoConnection) -> IoConnection {
    IoConnection {
        output: conn.output.clone(),
        target: conn.target.clone(),
        input: conn.input.clone(),
        parameter: conn.parameter.clone(),
        delay: normalize_f64(conn.delay),
        refire_count: conn.refire_count,
    }
}

pub(crate) fn normalize_entity(entity: &Entity) -> Entity {
    let mut blocks: Vec<Block> = entity.blocks.iter().map(normalize_block).collect();
    blocks.sort_by(|a, b| a.id.cmp(&b.id));
    Entity {
        id: entity.id.clone(),
        name: entity.name.clone(),
        classname: entity.classname.clone(),
        properties: entity.properties.clone(),
        blocks,
        connections: entity
            .connections
            .iter()
            .map(normalize_connection)
            .collect(),
        visgroup_ids: entity.visgroup_ids.clone(),
        vmf_entity_id: entity.vmf_entity_id,
        editor_meta: entity.editor_meta.clone().filter(|m| !m.is_empty()),
    }
}
