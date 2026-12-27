//! Source 2013 VMF importer converting parsed KeyValues into [`omni_map::Map`].

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    Block, DisplacementGrid, EditorMeta, Entity, Face, Map, Plane, UvAxis, VmfPreservedBlocks,
    parse_dispinfo_vmf,
};

use super::VmfError;
use super::extra::{
    merge_editor_meta, parse_connections_block, parse_editor_block, parse_visgroups_block,
    serialize_raw_subblock, visgroups_has_extra_structure,
};
use super::parser::{ENTRY_BLOCK_BIT, ENTRY_INDEX_MASK, VmfTreeData, parse_raw_tree};

/// Parse VMF text into an [`omni_map::Map`].
pub fn import_vmf(text: &str) -> Result<Map, VmfError> {
    let tree = parse_raw_tree(text)?;
    let mut world_properties = BTreeMap::new();
    let mut blocks = Vec::new();
    let mut entities = Vec::new();
    let mut visgroups = Vec::new();
    let mut vmf_extra = VmfPreservedBlocks::default();
    let mut saw_world = false;

    for &entry in tree.root_entries() {
        if (entry & ENTRY_BLOCK_BIT) == 0 {
            continue;
        }
        let block_idx = (entry & ENTRY_INDEX_MASK) as usize;
        let name = tree.block_name(block_idx);
        if name.eq_ignore_ascii_case("world") {
            saw_world = true;
            parse_world_block(
                &tree,
                block_idx,
                &mut world_properties,
                &mut blocks,
                &mut vmf_extra,
            )?;
        } else if name.eq_ignore_ascii_case("entity") {
            let entity = parse_entity_block(&tree, block_idx, entities.len() + 1)?;
            entities.push(entity);
        } else if name.eq_ignore_ascii_case("visgroups") {
            visgroups.extend(parse_visgroups_block(&tree, block_idx));
            if visgroups_has_extra_structure(&tree, block_idx) {
                vmf_extra.visgroups_raw = Some(serialize_raw_subblock(&tree, block_idx));
            }
        } else if name.eq_ignore_ascii_case("versioninfo") {
            vmf_extra.versioninfo_raw = Some(serialize_raw_subblock(&tree, block_idx));
        } else if name.eq_ignore_ascii_case("viewsettings") {
            vmf_extra.viewsettings_raw = Some(serialize_raw_subblock(&tree, block_idx));
        } else if name.eq_ignore_ascii_case("hidden") {
            vmf_extra
                .top_hidden_raw
                .push(serialize_raw_subblock(&tree, block_idx));
        } else if name.eq_ignore_ascii_case("cameras") {
            vmf_extra.cameras_raw = Some(serialize_raw_subblock(&tree, block_idx));
        } else if name.eq_ignore_ascii_case("cordon") {
            vmf_extra.cordon_raw = Some(serialize_raw_subblock(&tree, block_idx));
        } else if name.eq_ignore_ascii_case("cordons") {
            vmf_extra.cordons_raw = Some(serialize_raw_subblock(&tree, block_idx));
        } else {
            vmf_extra
                .extra_top_blocks
                .push(serialize_raw_subblock(&tree, block_idx));
        }
    }

    if !saw_world {
        return Err(VmfError::InvalidFormat(
            "VMF document is missing a `world` block".to_owned(),
        ));
    }

    separate_ids(&mut blocks, &mut entities);
    Ok(Map {
        world_properties,
        blocks,
        entities,
        visgroups,
        vmf_extra,
    })
}

/// Gives every block and object its own editor ID.
///
/// A VMF may number blocks and objects apart, so one number can name a hill and a lamp. The first
/// owner keeps it; the numbers written back to the VMF stay as they were.
fn separate_ids(blocks: &mut [Block], entities: &mut [Entity]) {
    let mut taken: HashSet<String> = HashSet::new();
    let mut claim = |id: &mut String, kind: char| {
        let mut n = 1;
        let mut free = id.clone();
        while !taken.insert(free.clone()) {
            free = match n {
                1 => format!("{kind}-{id}"),
                _ => format!("{kind}-{id}-{n}"),
            };
            n += 1;
        }
        *id = free;
    };
    for block in blocks {
        claim(&mut block.id, 'b');
    }
    for entity in entities {
        for block in &mut entity.blocks {
            claim(&mut block.id, 'b');
        }
        claim(&mut entity.id, 'e');
    }
}

/// Read a UTF-8 VMF file from disk and import it into an [`omni_map::Map`].
pub fn read_vmf(path: &Path) -> Result<Map, VmfError> {
    let text = fs::read_to_string(path)?;
    import_vmf(&text)
}

fn parse_world_block(
    tree: &VmfTreeData,
    block_idx: usize,
    world_properties: &mut BTreeMap<String, String>,
    blocks: &mut Vec<Block>,
    vmf_extra: &mut VmfPreservedBlocks,
) -> Result<(), VmfError> {
    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) == 0 {
            let (key, val) = tree.prop_key_val(entry as usize);
            if key.eq_ignore_ascii_case("id") {
                vmf_extra.world_id = parse_positive_u64(&val);
                continue;
            }
            world_properties.insert(key.into_owned(), val.into_owned());
        } else {
            let child_idx = (entry & ENTRY_INDEX_MASK) as usize;
            let child_name = tree.block_name(child_idx);
            if child_name.eq_ignore_ascii_case("solid") {
                let solid = parse_solid_block(tree, child_idx, blocks.len() + 1)?;
                blocks.push(solid);
            } else if child_name.eq_ignore_ascii_case("group") {
                vmf_extra
                    .world_groups_raw
                    .push(serialize_raw_subblock(tree, child_idx));
            } else if child_name.eq_ignore_ascii_case("hidden") {
                vmf_extra
                    .world_hidden_raw
                    .push(serialize_raw_subblock(tree, child_idx));
            } else {
                vmf_extra
                    .world_extra_blocks
                    .push(serialize_raw_subblock(tree, child_idx));
            }
        }
    }
    Ok(())
}

fn parse_entity_block(
    tree: &VmfTreeData,
    block_idx: usize,
    fallback_index: usize,
) -> Result<Entity, VmfError> {
    let mut id: Option<String> = None;
    let mut classname: Option<String> = None;
    let mut properties = BTreeMap::new();
    let mut blocks = Vec::new();
    let mut connections = Vec::new();
    let mut visgroup_ids = Vec::new();
    let mut editor_meta: Option<EditorMeta> = None;

    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) == 0 {
            let (key, val) = tree.prop_key_val(entry as usize);
            if key.eq_ignore_ascii_case("id") {
                id = Some(val.into_owned());
            } else if key.eq_ignore_ascii_case("classname") {
                classname = Some(val.into_owned());
            } else {
                properties.insert(key.into_owned(), val.into_owned());
            }
        } else {
            let child_idx = (entry & ENTRY_INDEX_MASK) as usize;
            let child_name = tree.block_name(child_idx);
            if child_name.eq_ignore_ascii_case("solid") {
                let solid = parse_solid_block(tree, child_idx, blocks.len() + 1)?;
                blocks.push(solid);
            } else if child_name.eq_ignore_ascii_case("connections") {
                connections.extend(parse_connections_block(tree, child_idx));
            } else if child_name.eq_ignore_ascii_case("editor") {
                let (vgs, meta) = parse_editor_block(tree, child_idx);
                for vg in vgs {
                    if !visgroup_ids.contains(&vg) {
                        visgroup_ids.push(vg);
                    }
                }
                merge_editor_meta(&mut editor_meta, meta);
            }
        }
    }

    let classname = classname.filter(|c| !c.trim().is_empty()).ok_or_else(|| {
        VmfError::InvalidFormat(format!(
            "entity block at line {} is missing `classname`",
            tree.blocks[block_idx].name_line
        ))
    })?;

    // Empires 2.39 multiplies `emp_info_params` `ImpRes`/`NFRes` by 5 by default
    // (`emp_sv_resource_multiplier_be`/`_nf = 5`). Convert imported VMF values to
    // actual in-game starting resources so Mapire values match in-game 1:1.
    if classname.eq_ignore_ascii_case("emp_info_params") {
        for (key, val) in &mut properties {
            if (key.eq_ignore_ascii_case("ImpRes") || key.eq_ignore_ascii_case("NFRes"))
                && let Ok(raw) = val.trim().parse::<f64>()
                && raw.is_finite()
                && raw >= 0.0
            {
                *val = ((raw * 5.0).round() as i64).to_string();
            }
        }
    }

    let vmf_entity_id = id.as_deref().and_then(parse_positive_u64);
    Ok(Entity {
        id: id.unwrap_or_else(|| format!("e-{fallback_index}")),
        name: None,
        classname,
        properties,
        blocks,
        connections,
        visgroup_ids,
        vmf_entity_id,
        editor_meta,
    })
}

fn parse_solid_block(
    tree: &VmfTreeData,
    block_idx: usize,
    fallback_index: usize,
) -> Result<Block, VmfError> {
    let mut id: Option<String> = None;
    let mut faces = Vec::new();
    let mut visgroup_ids = Vec::new();
    let mut editor_meta: Option<EditorMeta> = None;

    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) == 0 {
            let (key, val) = tree.prop_key_val(entry as usize);
            if key.eq_ignore_ascii_case("id") {
                id = Some(val.into_owned());
            }
        } else {
            let child_idx = (entry & ENTRY_INDEX_MASK) as usize;
            let child_name = tree.block_name(child_idx);
            if child_name.eq_ignore_ascii_case("side") {
                faces.push(parse_side_block(tree, child_idx)?);
            } else if child_name.eq_ignore_ascii_case("editor") {
                let (vgs, meta) = parse_editor_block(tree, child_idx);
                for vg in vgs {
                    if !visgroup_ids.contains(&vg) {
                        visgroup_ids.push(vg);
                    }
                }
                merge_editor_meta(&mut editor_meta, meta);
            }
        }
    }

    if faces.len() < 4 {
        return Err(VmfError::InvalidFormat(format!(
            "solid at line {} has only {} sides (expected at least 4)",
            tree.blocks[block_idx].name_line,
            faces.len()
        )));
    }

    let vmf_solid_id = id.as_deref().and_then(parse_positive_u64);
    Ok(Block {
        id: id.unwrap_or_else(|| format!("b-{fallback_index}")),
        name: None,
        faces,
        visgroup_ids,
        vmf_solid_id,
        editor_meta,
    })
}

fn parse_side_block(tree: &VmfTreeData, block_idx: usize) -> Result<Face, VmfError> {
    let mut vmf_side_id: Option<u64> = None;
    let mut plane_raw: Option<String> = None;
    let mut material = String::new();
    let mut uaxis_raw: Option<String> = None;
    let mut vaxis_raw: Option<String> = None;
    let mut rotation = 0.0f64;
    let mut lightmap_scale = 16u32;
    let mut smoothing_groups = 0u32;
    let mut displacement: Option<Arc<DisplacementGrid>> = None;
    let line = tree.blocks[block_idx].name_line;

    for &entry in tree.block_entries(block_idx) {
        if (entry & ENTRY_BLOCK_BIT) != 0 {
            let child_idx = (entry & ENTRY_INDEX_MASK) as usize;
            if tree.block_name(child_idx).eq_ignore_ascii_case("dispinfo") {
                let child_line = tree.blocks[child_idx].name_line;
                let raw = serialize_raw_subblock(tree, child_idx);
                let grid = parse_dispinfo_vmf(&raw).map_err(|err| {
                    VmfError::InvalidFormat(format!(
                        "invalid dispinfo block at line {child_line}: {err}"
                    ))
                })?;
                displacement = Some(Arc::new(grid));
            }
            continue;
        }
        let (key, val) = tree.prop_key_val(entry as usize);
        if key.eq_ignore_ascii_case("id") {
            vmf_side_id = parse_positive_u64(&val);
        } else if key.eq_ignore_ascii_case("plane") {
            plane_raw = Some(val.into_owned());
        } else if key.eq_ignore_ascii_case("material") {
            material = val.into_owned();
        } else if key.eq_ignore_ascii_case("uaxis") {
            uaxis_raw = Some(val.into_owned());
        } else if key.eq_ignore_ascii_case("vaxis") {
            vaxis_raw = Some(val.into_owned());
        } else if key.eq_ignore_ascii_case("rotation") {
            rotation = parse_finite_f64(&val, "rotation", line)?;
        } else if key.eq_ignore_ascii_case("lightmapscale") {
            lightmap_scale = val.trim().parse::<u32>().map_err(|_| {
                VmfError::InvalidFormat(format!(
                    "invalid lightmapscale `{val}` on side at line {line}"
                ))
            })?;
        } else if key.eq_ignore_ascii_case("smoothing_groups") {
            smoothing_groups = val.trim().parse::<u32>().map_err(|_| {
                VmfError::InvalidFormat(format!(
                    "invalid smoothing_groups `{val}` on side at line {line}"
                ))
            })?;
        }
    }

    let plane_str = plane_raw.ok_or_else(|| {
        VmfError::InvalidFormat(format!("side block at line {line} is missing `plane`"))
    })?;
    let pts = parse_plane_points(&plane_str, line)?;
    let plane = Plane::from_vmf_points(pts)?;
    let (default_u, default_v) = UvAxis::world_aligned(plane.normal);
    let u_axis = match uaxis_raw {
        Some(raw) => parse_uv_axis(&raw, "uaxis", line)?,
        None => default_u,
    };
    let v_axis = match vaxis_raw {
        Some(raw) => parse_uv_axis(&raw, "vaxis", line)?,
        None => default_v,
    };

    Ok(Face {
        plane,
        material,
        u_axis,
        v_axis,
        rotation,
        lightmap_scale,
        smoothing_groups,
        displacement,
        vmf_side_id,
    })
}

fn parse_positive_u64(raw: &str) -> Option<u64> {
    raw.trim()
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0 && n <= i64::MAX as u64)
}

fn parse_plane_points(raw: &str, line: u32) -> Result<[DVec3; 3], VmfError> {
    let mut rest = raw.trim();
    let mut points = [DVec3::ZERO; 3];
    for point in &mut points {
        rest = rest.trim_start();
        let after_open = rest.strip_prefix('(').ok_or_else(|| {
            VmfError::InvalidFormat(format!(
                "invalid plane `{raw}` at line {line}: expected `(`"
            ))
        })?;
        let close_idx = after_open.find(')').ok_or_else(|| {
            VmfError::InvalidFormat(format!("invalid plane `{raw}` at line {line}: missing `)`"))
        })?;
        let coords_str = &after_open[..close_idx];
        let mut parts = coords_str.split_whitespace();
        let x = parse_next_f64(&mut parts, raw, line)?;
        let y = parse_next_f64(&mut parts, raw, line)?;
        let z = parse_next_f64(&mut parts, raw, line)?;
        if parts.next().is_some() {
            return Err(VmfError::InvalidFormat(format!(
                "invalid plane `{raw}` at line {line}: expected 3 coordinates per point"
            )));
        }
        *point = DVec3::new(x, y, z);
        rest = &after_open[close_idx + 1..];
    }
    if !rest.trim().is_empty() {
        return Err(VmfError::InvalidFormat(format!(
            "invalid plane `{raw}` at line {line}: trailing tokens `{}`",
            rest.trim()
        )));
    }
    Ok(points)
}

fn parse_uv_axis(raw: &str, field: &str, line: u32) -> Result<UvAxis, VmfError> {
    let trimmed = raw.trim();
    let after_open = trimmed.strip_prefix('[').ok_or_else(|| {
        VmfError::InvalidFormat(format!(
            "invalid {field} `{raw}` at line {line}: expected `[`"
        ))
    })?;
    let close_idx = after_open.find(']').ok_or_else(|| {
        VmfError::InvalidFormat(format!(
            "invalid {field} `{raw}` at line {line}: missing `]`"
        ))
    })?;
    let inside = &after_open[..close_idx];
    let scale_str = after_open[close_idx + 1..].trim();

    let mut parts = inside.split_whitespace();
    let x = parse_next_f64(&mut parts, raw, line)?;
    let y = parse_next_f64(&mut parts, raw, line)?;
    let z = parse_next_f64(&mut parts, raw, line)?;
    let offset = parse_next_f64(&mut parts, raw, line)?;
    if parts.next().is_some() {
        return Err(VmfError::InvalidFormat(format!(
            "invalid {field} `{raw}` at line {line}: expected 4 numbers inside `[...]`"
        )));
    }
    let scale = parse_finite_f64(scale_str, field, line)?;

    Ok(UvAxis {
        axis: DVec3::new(x, y, z),
        offset,
        scale,
    })
}

fn parse_next_f64<'a>(
    parts: &mut impl Iterator<Item = &'a str>,
    raw: &str,
    line: u32,
) -> Result<f64, VmfError> {
    let token = parts.next().ok_or_else(|| {
        VmfError::InvalidFormat(format!(
            "unexpected end of numeric tuple `{raw}` at line {line}"
        ))
    })?;
    parse_finite_f64(token, "coordinate", line)
}

fn parse_finite_f64(token: &str, field: &str, line: u32) -> Result<f64, VmfError> {
    let value = token.trim().parse::<f64>().map_err(|_| {
        VmfError::InvalidFormat(format!(
            "invalid float `{token}` for `{field}` at line {line}"
        ))
    })?;
    if !value.is_finite() {
        return Err(VmfError::InvalidFormat(format!(
            "non-finite float `{token}` for `{field}` at line {line}"
        )));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plane_and_uv_axis_helpers() {
        let pts = parse_plane_points("(0 0 0) (128 0 0) (128 128 0)", 1).unwrap();
        assert_eq!(pts[0], DVec3::new(0.0, 0.0, 0.0));
        assert_eq!(pts[1], DVec3::new(128.0, 0.0, 0.0));
        assert_eq!(pts[2], DVec3::new(128.0, 128.0, 0.0));

        let uv = parse_uv_axis("[1 0 0 -16.5] 0.25", "uaxis", 1).unwrap();
        assert_eq!(uv.axis, DVec3::X);
        assert_eq!(uv.offset, -16.5);
        assert_eq!(uv.scale, 0.25);

        assert!(parse_plane_points("(0 0) (1 0 0) (0 1 0)", 1).is_err());
        assert!(parse_uv_axis("[1 0 0] 0.25", "uaxis", 1).is_err());
    }
}
