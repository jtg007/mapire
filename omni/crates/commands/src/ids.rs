use std::collections::BTreeSet;

use blake3::{Hash, Hasher};
use glam::DVec3;
use omni_map::{Block, EditorMeta, Entity, Face, Map, Plane, UvAxis, VmfPreservedBlocks};

use crate::error::CommandError;

const ID_ALPHABET: &[u8; 32] = b"0123456789abcdefghjkmnpqrstvwxyz";
const MIN_HASH_CHARS: usize = 5;

#[inline]
fn clean_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn hash_str(h: &mut Hasher, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_f64(h: &mut Hasher, v: f64) {
    h.update(&clean_f64(v).to_le_bytes());
}

fn hash_vec3(h: &mut Hasher, v: DVec3) {
    hash_f64(h, v.x);
    hash_f64(h, v.y);
    hash_f64(h, v.z);
}

fn hash_uv(h: &mut Hasher, uv: &UvAxis) {
    hash_vec3(h, uv.axis);
    hash_f64(h, uv.offset);
    hash_f64(h, uv.scale);
}

fn hash_face(h: &mut Hasher, face: &Face) {
    hash_vec3(h, face.plane.normal);
    hash_f64(h, face.plane.distance);
    hash_str(h, &face.material);
    hash_uv(h, &face.u_axis);
    hash_uv(h, &face.v_axis);
    hash_f64(h, face.rotation);
    h.update(&face.lightmap_scale.to_le_bytes());
    h.update(&face.smoothing_groups.to_le_bytes());
}

fn hash_block(h: &mut Hasher, block: &Block) {
    hash_str(h, &block.id);
    match &block.name {
        Some(name) => {
            h.update(&[1]);
            hash_str(h, name);
        }
        None => {
            h.update(&[0]);
        }
    }
    h.update(&(block.faces.len() as u64).to_le_bytes());
    for face in &block.faces {
        hash_face(h, face);
    }
}

fn hash_entity(h: &mut Hasher, entity: &Entity) {
    hash_str(h, &entity.id);
    match &entity.name {
        Some(name) => {
            h.update(&[1]);
            hash_str(h, name);
        }
        None => {
            h.update(&[0]);
        }
    }
    hash_str(h, &entity.classname);
    h.update(&(entity.properties.len() as u64).to_le_bytes());
    for (k, v) in &entity.properties {
        hash_str(h, k);
        hash_str(h, v);
    }
    let mut blocks: Vec<&Block> = entity.blocks.iter().collect();
    blocks.sort_by(|a, b| a.id.cmp(&b.id));
    h.update(&(blocks.len() as u64).to_le_bytes());
    for block in blocks {
        hash_block(h, block);
    }
}

/// Computes a deterministic, platform-independent `blake3` hash of a `Map`.
pub fn canonical_map_hash(map: &Map) -> Hash {
    let mut h = Hasher::new();
    h.update(b"omni-map-v1");
    h.update(&(map.world_properties.len() as u64).to_le_bytes());
    for (k, v) in &map.world_properties {
        hash_str(&mut h, k);
        hash_str(&mut h, v);
    }

    let mut blocks: Vec<&Block> = map.blocks.iter().collect();
    blocks.sort_by(|a, b| a.id.cmp(&b.id));
    h.update(&(blocks.len() as u64).to_le_bytes());
    for block in &blocks {
        hash_block(&mut h, block);
    }

    let mut entities: Vec<&Entity> = map.entities.iter().collect();
    entities.sort_by(|a, b| a.id.cmp(&b.id));
    h.update(&(entities.len() as u64).to_le_bytes());
    for entity in &entities {
        hash_entity(&mut h, entity);
    }

    if has_any_vmf_meta(map) {
        h.update(b"omni-vmf-meta-v1");
        hash_vmf_preserved(&mut h, &map.vmf_extra);
        for block in &blocks {
            hash_block_vmf_meta(&mut h, block);
        }
        for entity in &entities {
            hash_entity_vmf_meta(&mut h, entity);
        }
    }

    if has_any_extended_map_state(map) {
        h.update(b"omni-map-ext-v1");
        h.update(&(map.visgroups.len() as u64).to_le_bytes());
        for vg in &map.visgroups {
            h.update(&vg.id.to_le_bytes());
            hash_str(&mut h, &vg.name);
            h.update(&vg.color);
        }
        for block in &blocks {
            hash_block_ext(&mut h, block);
        }
        for entity in &entities {
            hash_entity_ext(&mut h, entity);
        }
    }

    h.finalize()
}

fn has_any_extended_map_state(map: &Map) -> bool {
    if !map.visgroups.is_empty() {
        return true;
    }
    if map.blocks.iter().any(block_has_ext) {
        return true;
    }
    map.entities.iter().any(|e| {
        !e.connections.is_empty()
            || !e.visgroup_ids.is_empty()
            || e.blocks.iter().any(block_has_ext)
    })
}

fn block_has_ext(block: &Block) -> bool {
    !block.visgroup_ids.is_empty() || block.faces.iter().any(|f| f.displacement.is_some())
}

fn hash_u32_slice(h: &mut Hasher, items: &[u32]) {
    h.update(&(items.len() as u64).to_le_bytes());
    for &item in items {
        h.update(&item.to_le_bytes());
    }
}

fn hash_block_ext(h: &mut Hasher, block: &Block) {
    hash_u32_slice(h, &block.visgroup_ids);
    for face in &block.faces {
        if let Some(d) = &face.displacement {
            h.update(&[1]);
            d.content_hash_into(&mut |b| {
                h.update(b);
            });
        } else {
            h.update(&[0]);
        }
    }
}

fn hash_entity_ext(h: &mut Hasher, entity: &Entity) {
    hash_u32_slice(h, &entity.visgroup_ids);
    h.update(&(entity.connections.len() as u64).to_le_bytes());
    for conn in &entity.connections {
        hash_str(h, &conn.output);
        hash_str(h, &conn.target);
        hash_str(h, &conn.input);
        hash_str(h, &conn.parameter);
        hash_f64(h, conn.delay);
        h.update(&conn.refire_count.to_le_bytes());
    }
    let mut blocks: Vec<&Block> = entity.blocks.iter().collect();
    blocks.sort_by(|a, b| a.id.cmp(&b.id));
    for block in blocks {
        hash_block_ext(h, block);
    }
}

fn has_any_vmf_meta(map: &Map) -> bool {
    if !map.vmf_extra.is_empty() {
        return true;
    }
    if map.blocks.iter().any(block_has_vmf_meta) {
        return true;
    }
    map.entities.iter().any(|e| {
        e.vmf_entity_id.is_some()
            || e.editor_meta.as_ref().is_some_and(|m| !m.is_empty())
            || e.blocks.iter().any(block_has_vmf_meta)
    })
}

fn block_has_vmf_meta(block: &Block) -> bool {
    block.vmf_solid_id.is_some()
        || block.editor_meta.as_ref().is_some_and(|m| !m.is_empty())
        || block.faces.iter().any(|f| f.vmf_side_id.is_some())
}

fn hash_opt_u64(h: &mut Hasher, v: Option<u64>) {
    match v {
        Some(n) => {
            h.update(&[1]);
            h.update(&n.to_le_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
}

fn hash_opt_str(h: &mut Hasher, v: Option<&str>) {
    match v {
        Some(s) => {
            h.update(&[1]);
            hash_str(h, s);
        }
        None => {
            h.update(&[0]);
        }
    }
}

fn hash_str_slice(h: &mut Hasher, items: &[String]) {
    h.update(&(items.len() as u64).to_le_bytes());
    for item in items {
        hash_str(h, item);
    }
}

fn hash_editor_meta(h: &mut Hasher, meta: Option<&EditorMeta>) {
    match meta.filter(|m| !m.is_empty()) {
        None => {
            h.update(&[0]);
        }
        Some(m) => {
            h.update(&[1]);
            hash_opt_str(h, m.color.as_deref());
            hash_opt_u64(h, m.group_id);
            hash_opt_str(h, m.visgroupshown.as_deref());
            hash_opt_str(h, m.visgroupautoshown.as_deref());
            hash_opt_str(h, m.comments.as_deref());
            hash_opt_str(h, m.logicalpos.as_deref());
            h.update(&(m.extra_properties.len() as u64).to_le_bytes());
            for (k, v) in &m.extra_properties {
                hash_str(h, k);
                hash_str(h, v);
            }
            hash_str_slice(h, &m.extra_subblocks);
        }
    }
}

fn hash_vmf_preserved(h: &mut Hasher, extra: &VmfPreservedBlocks) {
    hash_opt_u64(h, extra.world_id);
    hash_opt_str(h, extra.versioninfo_raw.as_deref());
    hash_opt_str(h, extra.viewsettings_raw.as_deref());
    hash_opt_str(h, extra.visgroups_raw.as_deref());
    hash_str_slice(h, &extra.world_groups_raw);
    hash_str_slice(h, &extra.world_hidden_raw);
    hash_str_slice(h, &extra.world_extra_blocks);
    hash_str_slice(h, &extra.top_hidden_raw);
    hash_opt_str(h, extra.cameras_raw.as_deref());
    hash_opt_str(h, extra.cordon_raw.as_deref());
    hash_opt_str(h, extra.cordons_raw.as_deref());
    hash_str_slice(h, &extra.extra_top_blocks);
}

fn hash_block_vmf_meta(h: &mut Hasher, block: &Block) {
    hash_opt_u64(h, block.vmf_solid_id);
    hash_editor_meta(h, block.editor_meta.as_ref());
    for face in &block.faces {
        hash_opt_u64(h, face.vmf_side_id);
    }
}

fn hash_entity_vmf_meta(h: &mut Hasher, entity: &Entity) {
    hash_opt_u64(h, entity.vmf_entity_id);
    hash_editor_meta(h, entity.editor_meta.as_ref());
    let mut blocks: Vec<&Block> = entity.blocks.iter().collect();
    blocks.sort_by(|a, b| a.id.cmp(&b.id));
    for block in blocks {
        hash_block_vmf_meta(h, block);
    }
}

/// Normalizes a `Map` in place: sorts blocks and entities by `id` and eliminates `-0.0`.
pub(crate) fn canonicalize_map(map: &mut Map) {
    for block in &mut map.blocks {
        normalize_block(block);
    }
    map.blocks.sort_by(|a, b| a.id.cmp(&b.id));

    for entity in &mut map.entities {
        for block in &mut entity.blocks {
            normalize_block(block);
        }
        entity.blocks.sort_by(|a, b| a.id.cmp(&b.id));
    }
    map.entities.sort_by(|a, b| a.id.cmp(&b.id));
}

fn normalize_block(block: &mut Block) {
    for face in &mut block.faces {
        face.plane = Plane {
            normal: DVec3::new(
                clean_f64(face.plane.normal.x),
                clean_f64(face.plane.normal.y),
                clean_f64(face.plane.normal.z),
            ),
            distance: clean_f64(face.plane.distance),
        };
        face.u_axis = UvAxis {
            axis: DVec3::new(
                clean_f64(face.u_axis.axis.x),
                clean_f64(face.u_axis.axis.y),
                clean_f64(face.u_axis.axis.z),
            ),
            offset: clean_f64(face.u_axis.offset),
            scale: clean_f64(face.u_axis.scale),
        };
        face.v_axis = UvAxis {
            axis: DVec3::new(
                clean_f64(face.v_axis.axis.x),
                clean_f64(face.v_axis.axis.y),
                clean_f64(face.v_axis.axis.z),
            ),
            offset: clean_f64(face.v_axis.offset),
            scale: clean_f64(face.v_axis.scale),
        };
        face.rotation = clean_f64(face.rotation);
    }
}

/// Serializes a `Map` to canonical, deterministically ordered UTF-8 JSON (`\n` line endings).
pub fn canonical_map_json(map: &Map) -> Result<String, CommandError> {
    let mut normalized = map.clone();
    canonicalize_map(&mut normalized);
    serde_json::to_string_pretty(&normalized)
        .map_err(|e| CommandError::Serialization(e.to_string()))
}

/// Generates a deterministic short ID (`b-k7f3q` or `e-k7f3q`) from map state, command, sequence,
/// and sub-index, extending by 1 character on collision against any active or previously issued ID.
pub(crate) fn generate_id(
    prefix: char,
    map_hash: &Hash,
    cmd_bytes: &[u8],
    seq: u64,
    sub_index: u32,
    used_ids: &mut BTreeSet<String>,
) -> String {
    let mut h = Hasher::new();
    h.update(&[prefix as u8]);
    h.update(map_hash.as_bytes());
    h.update(&(cmd_bytes.len() as u64).to_le_bytes());
    h.update(cmd_bytes);
    h.update(&seq.to_le_bytes());
    h.update(&sub_index.to_le_bytes());

    let mut raw = [0u8; 64];
    h.finalize_xof().fill(&mut raw);
    let encoded = encode_base32(&raw);

    let mut len = MIN_HASH_CHARS;
    loop {
        let candidate = format!("{prefix}-{}", &encoded[..len.min(encoded.len())]);
        if used_ids.insert(candidate.clone()) {
            return candidate;
        }
        len += 1;
        if len > encoded.len() {
            // Practically unreachable (32^102 space), deterministic fallback.
            let fallback = format!("{prefix}-{encoded}-{seq}-{sub_index}");
            used_ids.insert(fallback.clone());
            return fallback;
        }
    }
}

fn encode_base32(bytes: &[u8]) -> String {
    let mut out = String::with_capacity((bytes.len() * 8) / 5);
    let mut bit_buf: u32 = 0;
    let mut bit_count: u32 = 0;
    for &b in bytes {
        bit_buf = (bit_buf << 8) | u32::from(b);
        bit_count += 8;
        while bit_count >= 5 {
            bit_count -= 5;
            let idx = ((bit_buf >> bit_count) & 0x1F) as usize;
            out.push(ID_ALPHABET[idx] as char);
        }
    }
    out
}
