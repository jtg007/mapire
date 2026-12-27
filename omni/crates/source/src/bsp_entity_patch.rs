//! Fast `< 1 s` Source BSP Lump-0 (`LUMP_ENTITIES`) entity-hotpatcher (Paket 4.2b).
//!
//! Updates `worldspawn` properties, dynamic point/brush entity keyvalues, and `\x1b`-delimited
//! I/O connections inside an existing compiled BSP without rerunning VBSP/VVIS/VRAD, while
//! preserving VBSP-assigned brush submodel indices (`"model" "*N"`), `func_areaportal`
//! `"portalnumber"`, and compiled static/baked entries verbatim.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::Path;

use omni_map::{Entity, Map};
use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::bsp_pak::{BSP_LUMP_COUNT, LUMP_ENTITIES, parse_bsp_header};
use crate::bsp_telemetry::parse_entity_lump_text;
use crate::vpk::AssetError;

const BSP_HEADER_SIZE: usize = 8 + BSP_LUMP_COUNT * 16 + 4;
const BSP_IO_SEP: char = '\x1b';

/// Classes completely stripped out of Lump 0 by VBSP (compiled into geometry/game lump/overlays).
const VBSP_STRIPPED_CLASSES: &[&str] = &[
    "prop_static",
    "func_detail",
    "func_viscluster",
    "info_overlay",
    "env_cubemap",
];

/// Internal VBSP `worldspawn` keys preserved from the existing Lump 0 before overlaying map keys.
const PRESERVED_WORLD_KEYS: &[&str] = &[
    "classname",
    "hammerid",
    "mapversion",
    "maxpropscreenwidth",
    "minpropscreenwidth",
    "world_mins",
    "world_maxs",
    "comment",
];

/// Baked / compiler-owned Lump-0 entities preserved verbatim from the existing BSP when present.
const PRESERVED_BAKED_CLASSES: &[&str] = &[
    "light",
    "light_spot",
    "light_projected",
    "light_directional",
    "light_environment",
    "info_overlay_accessor",
    "env_sun",
    "sky_camera",
];

/// Summary of an in-memory or on-disk BSP Lump-0 entity hotpatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BspEntityPatchSummary {
    pub entities_written: usize,
    pub old_lump_bytes: usize,
    pub new_lump_bytes: usize,
    pub preserved_brush_models: usize,
}

/// Parses Source BSP Lump 0 (`LUMP_ENTITIES`) preserving duplicate keys (such as multiple I/O
/// connections sharing the same output name like `"OnTrigger"`).
pub fn parse_bsp_entity_lump(bsp_bytes: &[u8]) -> Result<Vec<Vec<(String, String)>>, AssetError> {
    let (_version, lumps) = parse_bsp_header(bsp_bytes)?;
    let ent = lumps[LUMP_ENTITIES];
    let slice = &bsp_bytes[ent.offset as usize..(ent.offset + ent.length) as usize];
    if ent.fourcc != 0 || (slice.len() >= 4 && &slice[0..4] == b"LZMA") {
        return Err(AssetError::InvalidFormat(
            "BSP Lump 0 (LUMP_ENTITIES) is LZMA-compressed; decompress or recompile before hotpatching"
                .to_owned(),
        ));
    }
    let text = String::from_utf8_lossy(slice);
    Ok(parse_entity_lump_text(&text))
}

/// Patches BSP Lump 0 in memory from `map`, returning `(patched_bsp_bytes, summary)`.
pub fn patch_bsp_entity_lump_bytes(
    bsp_bytes: &[u8],
    map: &Map,
) -> Result<(Vec<u8>, BspEntityPatchSummary), AssetError> {
    let (_version, lumps) = parse_bsp_header(bsp_bytes)?;
    let old_lump = lumps[LUMP_ENTITIES];
    let existing = parse_bsp_entity_lump(bsp_bytes)?;

    let mut old_world: Option<&Vec<(String, String)>> = None;
    let mut old_brush_entries: Vec<&Vec<(String, String)>> = Vec::new();
    let mut preserved_baked: Vec<&Vec<(String, String)>> = Vec::new();

    for ent in &existing {
        let Some(cls) = get_key_ci(ent, "classname") else {
            continue;
        };
        let low = cls.trim().to_ascii_lowercase();
        if low == "worldspawn" {
            if old_world.is_none() {
                old_world = Some(ent);
            }
            continue;
        }
        if is_brush_model_entry(ent) {
            old_brush_entries.push(ent);
            continue;
        }
        if PRESERVED_BAKED_CLASSES.contains(&low.as_str()) {
            preserved_baked.push(ent);
        }
    }

    let mut by_hammerid: BTreeMap<u64, usize> = BTreeMap::new();
    let mut by_class: BTreeMap<String, VecDeque<usize>> = BTreeMap::new();
    for (idx, ent) in old_brush_entries.iter().enumerate() {
        if let Some(id_str) = get_key_ci(ent, "hammerid")
            && let Ok(id) = id_str.trim().parse::<u64>()
        {
            by_hammerid.entry(id).or_insert(idx);
        }
        if let Some(cls) = get_key_ci(ent, "classname") {
            by_class
                .entry(cls.trim().to_ascii_lowercase())
                .or_default()
                .push_back(idx);
        }
    }
    let mut used_brush = vec![false; old_brush_entries.len()];
    let mut matched_brush: Vec<Option<usize>> = vec![None; map.entities.len()];

    // Pass 1: match brush entities with explicit `vmf_entity_id`/`hammerid` first so later
    // entities with known IDs never lose their `*N` submodel to an earlier un-ID'd fallback.
    for (ent_idx, entity) in map.entities.iter().enumerate() {
        let cls_low = entity.classname.trim().to_ascii_lowercase();
        if !is_patchable_brush_entity(entity, &cls_low) {
            continue;
        }
        if let Some(target_id) = entity_hammerid_u64(entity)
            && let Some(&old_idx) = by_hammerid.get(&target_id)
            && !used_brush[old_idx]
            && get_key_ci(old_brush_entries[old_idx], "classname")
                .is_some_and(|c| c.trim().eq_ignore_ascii_case(&cls_low))
        {
            used_brush[old_idx] = true;
            matched_brush[ent_idx] = Some(old_idx);
        }
    }

    // Pass 2: assign remaining brush entities from unused `by_class` FIFO entries.
    for (ent_idx, entity) in map.entities.iter().enumerate() {
        let cls_low = entity.classname.trim().to_ascii_lowercase();
        if !is_patchable_brush_entity(entity, &cls_low) || matched_brush[ent_idx].is_some() {
            continue;
        }
        if let Some(queue) = by_class.get_mut(&cls_low) {
            while let Some(old_idx) = queue.pop_front() {
                if !used_brush[old_idx] {
                    used_brush[old_idx] = true;
                    matched_brush[ent_idx] = Some(old_idx);
                    break;
                }
            }
        }
    }

    let mut new_entities: Vec<Vec<(String, String)>> = Vec::with_capacity(map.entities.len() + 4);
    new_entities.push(build_worldspawn(old_world, map));

    let mut preserved_brush_models = 0usize;
    for (ent_idx, entity) in map.entities.iter().enumerate() {
        let cls_low = entity.classname.trim().to_ascii_lowercase();
        if cls_low.is_empty() {
            return Err(AssetError::InvalidFormat(format!(
                "entity `{}` has an empty classname",
                entity.id
            )));
        }
        if cls_low == "worldspawn"
            || VBSP_STRIPPED_CLASSES.contains(&cls_low.as_str())
            || PRESERVED_BAKED_CLASSES.contains(&cls_low.as_str())
        {
            continue;
        }

        if entity.is_brush_entity() {
            let Some(old_idx) = matched_brush[ent_idx] else {
                return Err(AssetError::InvalidFormat(format!(
                    "brush entity `{}` (`{}`) has no compiled `*N` model in BSP Lump 0; full VBSP recompile required",
                    entity.id, entity.classname
                )));
            };
            preserved_brush_models += 1;
            new_entities.push(build_brush_entity(entity, old_brush_entries[old_idx]));
        } else {
            new_entities.push(build_point_entity(entity));
        }
    }

    for baked in preserved_baked {
        new_entities.push(baked.clone());
    }

    let serialized = serialize_entity_lump(&new_entities)?;
    let old_len = old_lump.length as usize;
    let new_len = serialized.len();
    let old_off = old_lump.offset as usize;

    let mut out =
        if old_off >= BSP_HEADER_SIZE && old_off.saturating_add(old_len) == bsp_bytes.len() {
            let mut buf = bsp_bytes[..old_off].to_vec();
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            let new_off = buf.len() as u32;
            buf.extend_from_slice(&serialized);
            write_lump0_header(&mut buf, new_off, new_len as u32, old_lump.version);
            buf
        } else if old_off >= BSP_HEADER_SIZE && new_len <= old_len {
            let mut buf = bsp_bytes.to_vec();
            buf[old_off..old_off + new_len].copy_from_slice(&serialized);
            buf[old_off + new_len..old_off + old_len].fill(0);
            write_lump0_header(&mut buf, old_off as u32, new_len as u32, old_lump.version);
            buf
        } else {
            let mut buf = bsp_bytes.to_vec();
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            let new_off = buf.len() as u32;
            buf.extend_from_slice(&serialized);
            write_lump0_header(&mut buf, new_off, new_len as u32, old_lump.version);
            buf
        };

    // Keep overall BSP size 4-byte aligned when appending.
    if out.len() == bsp_bytes.len() {
        // In-place replacement kept exact alignment.
    } else {
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }

    Ok((
        out,
        BspEntityPatchSummary {
            entities_written: new_entities.len(),
            old_lump_bytes: old_len,
            new_lump_bytes: new_len,
            preserved_brush_models,
        },
    ))
}

/// Atomically patches Lump 0 of `bsp_path` on disk using `map`.
pub fn patch_bsp_entity_lump_file(
    bsp_path: &Path,
    map: &Map,
) -> Result<BspEntityPatchSummary, AssetError> {
    let original = fs::read(bsp_path)?;
    let (patched, summary) = patch_bsp_entity_lump_bytes(&original, map)?;
    atomic_write_bytes(bsp_path, &patched)?;
    Ok(summary)
}

fn build_worldspawn(old_world: Option<&Vec<(String, String)>>, map: &Map) -> Vec<(String, String)> {
    let mut kvs: Vec<(String, String)> = Vec::new();
    let mut key_positions: BTreeMap<String, usize> = BTreeMap::new();

    if let Some(old) = old_world {
        for (k, v) in old {
            let low = k.to_ascii_lowercase();
            if !PRESERVED_WORLD_KEYS.contains(&low.as_str()) {
                continue;
            }
            if let Some(&pos) = key_positions.get(&low) {
                kvs[pos] = (k.clone(), v.clone());
            } else {
                key_positions.insert(low, kvs.len());
                kvs.push((k.clone(), v.clone()));
            }
        }
    }

    for (k, v) in &map.world_properties {
        if k.eq_ignore_ascii_case("id") || k.eq_ignore_ascii_case("classname") {
            continue;
        }
        upsert_kv(&mut kvs, &mut key_positions, k, v);
    }

    if let Some(wid) = map.vmf_extra.world_id
        && !key_positions.contains_key("hammerid")
    {
        upsert_kv(&mut kvs, &mut key_positions, "hammerid", &wid.to_string());
    }
    upsert_kv(&mut kvs, &mut key_positions, "classname", "worldspawn");
    kvs
}

fn is_patchable_brush_entity(entity: &Entity, cls_low: &str) -> bool {
    entity.is_brush_entity()
        && cls_low != "worldspawn"
        && !VBSP_STRIPPED_CLASSES.contains(&cls_low)
        && !PRESERVED_BAKED_CLASSES.contains(&cls_low)
}

fn entity_hammerid_u64(entity: &Entity) -> Option<u64> {
    entity.vmf_entity_id.or_else(|| {
        entity
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("hammerid"))
            .and_then(|(_, v)| v.trim().parse::<u64>().ok())
    })
}

fn build_brush_entity(entity: &Entity, old: &[(String, String)]) -> Vec<(String, String)> {
    let mut kvs: Vec<(String, String)> = Vec::with_capacity(entity.properties.len() + 4);
    if let Some(model) = get_key_ci(old, "model") {
        kvs.push(("model".to_owned(), model.to_owned()));
    }
    if let Some(portal) = get_key_ci(old, "portalnumber") {
        kvs.push(("portalnumber".to_owned(), portal.to_owned()));
    }
    // The compiled model is built around the pivot it got at build time, so that one has to stay.
    if entity.origin().is_none()
        && let Some(pivot) = get_key_ci(old, "origin")
    {
        kvs.push(("origin".to_owned(), pivot.to_owned()));
    }

    for (k, v) in &entity.properties {
        if k.eq_ignore_ascii_case("id")
            || k.eq_ignore_ascii_case("classname")
            || k.eq_ignore_ascii_case("model")
            || k.eq_ignore_ascii_case("portalnumber")
            || k.eq_ignore_ascii_case("hammerid")
        {
            continue;
        }
        kvs.push((k.clone(), v.clone()));
    }

    push_hammerid(&mut kvs, entity, Some(old));
    kvs.push(("classname".to_owned(), entity.classname.clone()));
    for conn in &entity.connections {
        kvs.push((conn.output.clone(), conn.to_vmf_value_with_sep(BSP_IO_SEP)));
    }
    kvs
}

fn build_point_entity(entity: &Entity) -> Vec<(String, String)> {
    let mut kvs: Vec<(String, String)> = Vec::with_capacity(entity.properties.len() + 3);
    for (k, v) in &entity.properties {
        if k.eq_ignore_ascii_case("id")
            || k.eq_ignore_ascii_case("classname")
            || k.eq_ignore_ascii_case("hammerid")
        {
            continue;
        }
        kvs.push((k.clone(), v.clone()));
    }

    push_hammerid(&mut kvs, entity, None);
    kvs.push(("classname".to_owned(), entity.classname.clone()));
    for conn in &entity.connections {
        kvs.push((conn.output.clone(), conn.to_vmf_value_with_sep(BSP_IO_SEP)));
    }
    kvs
}

fn push_hammerid(
    kvs: &mut Vec<(String, String)>,
    entity: &Entity,
    old: Option<&[(String, String)]>,
) {
    if let Some(id) = entity.vmf_entity_id {
        kvs.push(("hammerid".to_owned(), id.to_string()));
    } else if let Some(val) = entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("hammerid"))
        .map(|(_, v)| v.as_str())
    {
        kvs.push(("hammerid".to_owned(), val.to_owned()));
    } else if let Some(old_kvs) = old
        && let Some(val) = get_key_ci(old_kvs, "hammerid")
    {
        kvs.push(("hammerid".to_owned(), val.to_owned()));
    }
}

fn upsert_kv(
    kvs: &mut Vec<(String, String)>,
    index: &mut BTreeMap<String, usize>,
    key: &str,
    val: &str,
) {
    let low = key.to_ascii_lowercase();
    if let Some(&pos) = index.get(&low) {
        kvs[pos].1 = val.to_owned();
    } else {
        index.insert(low, kvs.len());
        kvs.push((key.to_owned(), val.to_owned()));
    }
}

fn serialize_entity_lump(entities: &[Vec<(String, String)>]) -> Result<Vec<u8>, AssetError> {
    let mut out = String::with_capacity(entities.len().saturating_mul(128) + 1);
    for ent in entities {
        out.push_str("{\n");
        for (k, v) in ent {
            validate_lump_token(k, "key")?;
            validate_lump_token(v, "value")?;
            out.push('"');
            out.push_str(k);
            out.push_str("\" \"");
            out.push_str(v);
            out.push_str("\"\n");
        }
        out.push_str("}\n");
    }
    let mut bytes = out.into_bytes();
    bytes.push(0);
    Ok(bytes)
}

fn validate_lump_token(token: &str, role: &str) -> Result<(), AssetError> {
    if token.contains('"') || token.contains('\r') || token.contains('\n') || token.contains('\0') {
        return Err(AssetError::InvalidFormat(format!(
            "BSP entity {role} contains illegal delimiter character (quote, newline, or NUL)"
        )));
    }
    Ok(())
}

fn is_brush_model_entry(ent: &[(String, String)]) -> bool {
    get_key_ci(ent, "model").is_some_and(|m| m.trim().starts_with('*'))
}

fn get_key_ci<'a>(ent: &'a [(String, String)], key: &str) -> Option<&'a str> {
    ent.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn write_lump0_header(buf: &mut [u8], offset: u32, length: u32, version: i32) {
    let base = 8 + LUMP_ENTITIES * 16;
    buf[base..base + 4].copy_from_slice(&offset.to_le_bytes());
    buf[base + 4..base + 8].copy_from_slice(&length.to_le_bytes());
    buf[base + 8..base + 12].copy_from_slice(&version.to_le_bytes());
    buf[base + 12..base + 16].copy_from_slice(&0u32.to_le_bytes());
}
