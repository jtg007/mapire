//! Compile-delta geometry hashing and pure VMF cordon formatting (Paket 4.2b).
//!
//! Uses a pure-Rust FIPS 180-4 SHA-256 digest (`sha256.rs`) with zero external dependencies and
//! zero `std::fs` access so Linux and Windows/Wine always produce bit-identical 64-char hex keys.

use glam::DVec3;

use crate::geometry::UvAxis;
use crate::model::{Block, Entity, Face, Map};
use crate::sha256::Sha256;

/// Entities whose edits bake into VBSP/VVIS/VRAD lumps and therefore require a full recompile
/// instead of a `< 1 s` BSP Lump-0 entity hotpatch.
const BAKED_COMPILE_ENTITIES: &[&str] = &[
    "prop_static",
    "light",
    "light_spot",
    "light_projected",
    "light_directional",
    "light_environment",
    "env_sun",
    "env_cubemap",
    "sky_camera",
    "info_overlay",
    "func_detail",
    "func_viscluster",
    "func_areaportal",
];

/// `worldspawn` keys consumed by VBSP/VVIS/VRAD at compile time.
const COMPILE_WORLD_KEYS: &[&str] = &[
    "skyname",
    "detailmaterial",
    "detailvbsp",
    "maxpropscreenwidth",
    "minpropscreenwidth",
    "_minlight",
    "_ambient",
];

/// Returns `true` if editing an entity with `classname` requires VBSP/VVIS/VRAD recompilation.
pub fn is_baked_compile_entity(classname: &str) -> bool {
    let low = classname.trim().to_ascii_lowercase();
    BAKED_COMPILE_ENTITIES.contains(&low.as_str())
}

/// Computes a deterministic SHA-256 hex digest over only the map state that requires
/// VBSP/VVIS/VRAD recompilation.
///
/// Editing dynamic point-entity properties/connections, adding/removing non-baked point entities,
/// changing non-geometry brush-entity keyvalues/I/O, or modifying `name`/`visgroup_ids`/
/// `editor_meta` leaves this digest unchanged so callers can run `< 1 s` Lump-0 hotpatching.
pub fn geometry_compile_hash(map: &Map) -> String {
    let mut h = Sha256::new();
    h.update(b"omni-compile-geom-v1");

    // 1. Worldspawn keys affecting VBSP/VRAD.
    for &key in COMPILE_WORLD_KEYS {
        hash_str(&mut h, key);
        let val = map
            .world_properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str());
        hash_opt_str(&mut h, val);
    }

    // 2. Worldspawn geometry blocks (ignoring `name`, `visgroup_ids`, `editor_meta`).
    let mut world_blocks: Vec<&Block> = map.blocks.iter().collect();
    world_blocks.sort_by(|a, b| a.id.cmp(&b.id));
    h.update(&(world_blocks.len() as u64).to_le_bytes());
    for block in world_blocks {
        hash_block_geometry(&mut h, block);
    }

    // 3. Brush entities (geometry + brush-model identity) sorted by `id`.
    let mut brush_entities: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| e.is_brush_entity())
        .collect();
    brush_entities.sort_by(|a, b| a.id.cmp(&b.id));
    h.update(&(brush_entities.len() as u64).to_le_bytes());
    for entity in brush_entities {
        hash_str(&mut h, &entity.id);
        hash_str(&mut h, &entity.classname.trim().to_ascii_lowercase());
        let mut blocks: Vec<&Block> = entity.blocks.iter().collect();
        blocks.sort_by(|a, b| a.id.cmp(&b.id));
        h.update(&(blocks.len() as u64).to_le_bytes());
        for block in blocks {
            hash_block_geometry(&mut h, block);
        }
    }

    // 4. Baked VBSP/VRAD entities (classname + properties + blocks) sorted by `id`.
    let mut baked_entities: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| is_baked_compile_entity(&e.classname))
        .collect();
    baked_entities.sort_by(|a, b| a.id.cmp(&b.id));
    h.update(&(baked_entities.len() as u64).to_le_bytes());
    for entity in baked_entities {
        hash_str(&mut h, &entity.id);
        hash_str(&mut h, &entity.classname.trim().to_ascii_lowercase());
        h.update(&(entity.properties.len() as u64).to_le_bytes());
        for (k, v) in &entity.properties {
            hash_str(&mut h, k);
            hash_str(&mut h, v);
        }
        let mut blocks: Vec<&Block> = entity.blocks.iter().collect();
        blocks.sort_by(|a, b| a.id.cmp(&b.id));
        h.update(&(blocks.len() as u64).to_le_bytes());
        for block in blocks {
            hash_block_geometry(&mut h, block);
        }
    }

    h.finalize_hex()
}

/// Formats a canonical Hammer `cordon { ... }` VMF block for `map.vmf_extra.cordon_raw`.
pub fn format_cordon_vmf_block(active: bool, min: [f64; 3], max: [f64; 3]) -> String {
    let lo = [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])];
    let hi = [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])];
    let active_flag = if active { "1" } else { "0" };
    format!(
        "cordon\n{{\n\t\"mins\" \"({} {} {})\"\n\t\"maxs\" \"({} {} {})\"\n\t\"active\" \"{active_flag}\"\n}}",
        fmt_coord(lo[0]),
        fmt_coord(lo[1]),
        fmt_coord(lo[2]),
        fmt_coord(hi[0]),
        fmt_coord(hi[1]),
        fmt_coord(hi[2]),
    )
}

fn hash_block_geometry(h: &mut Sha256, block: &Block) {
    hash_str(h, &block.id);
    h.update(&(block.faces.len() as u64).to_le_bytes());
    for face in &block.faces {
        hash_face_geometry(h, face);
    }
}

fn hash_face_geometry(h: &mut Sha256, face: &Face) {
    hash_vec3(h, face.plane.normal);
    hash_f64(h, face.plane.distance);
    hash_str(h, &face.material);
    hash_uv(h, &face.u_axis);
    hash_uv(h, &face.v_axis);
    hash_f64(h, face.rotation);
    h.update(&face.lightmap_scale.to_le_bytes());
    h.update(&face.smoothing_groups.to_le_bytes());
    match face.displacement.as_deref() {
        Some(disp) => {
            h.update(&[1]);
            disp.content_hash_into(&mut |bytes| h.update(bytes));
        }
        None => h.update(&[0]),
    }
}

fn hash_uv(h: &mut Sha256, uv: &UvAxis) {
    hash_vec3(h, uv.axis);
    hash_f64(h, uv.offset);
    hash_f64(h, uv.scale);
}

fn hash_vec3(h: &mut Sha256, v: DVec3) {
    hash_f64(h, v.x);
    hash_f64(h, v.y);
    hash_f64(h, v.z);
}

#[inline]
fn hash_f64(h: &mut Sha256, v: f64) {
    let cleaned = if v == 0.0 { 0.0 } else { v };
    h.update(&cleaned.to_le_bytes());
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_opt_str(h: &mut Sha256, s: Option<&str>) {
    match s {
        Some(val) => {
            h.update(&[1]);
            hash_str(h, val);
        }
        None => h.update(&[0]),
    }
}

fn fmt_coord(value: f64) -> String {
    let cleaned = if value.abs() < 1e-9 { 0.0 } else { value };
    let formatted = format!("{cleaned:.6}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}
