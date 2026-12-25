use glam::DVec3;
use omni_map::{Block, Map};

use crate::anchor::{finite_vec3, resolve_position};
use crate::command::{BlockSpec, DEFAULT_WALL_MATERIAL};
use crate::error::CommandError;

pub(crate) struct TargetSelection {
    pub block_indices: Vec<usize>,
    pub entity_indices: Vec<usize>,
    pub entity_blocks: Vec<(usize, usize)>,
}

impl TargetSelection {
    fn world_block(i: usize) -> Self {
        Self {
            block_indices: vec![i],
            entity_indices: Vec::new(),
            entity_blocks: Vec::new(),
        }
    }

    fn entity(i: usize) -> Self {
        Self {
            block_indices: Vec::new(),
            entity_indices: vec![i],
            entity_blocks: Vec::new(),
        }
    }

    fn entity_block(eidx: usize, bidx: usize) -> Self {
        Self {
            block_indices: Vec::new(),
            entity_indices: Vec::new(),
            entity_blocks: vec![(eidx, bidx)],
        }
    }
}

pub(crate) fn find_entity_block(
    map: &Map,
    target: &str,
) -> Result<Option<(usize, usize)>, CommandError> {
    for (eidx, entity) in map.entities.iter().enumerate() {
        if let Some(bidx) = entity.blocks.iter().position(|b| b.id == target) {
            return Ok(Some((eidx, bidx)));
        }
    }
    let mut matches = Vec::new();
    for (eidx, entity) in map.entities.iter().enumerate() {
        for (bidx, block) in entity.blocks.iter().enumerate() {
            if block.name.as_deref() == Some(target) {
                matches.push((eidx, bidx));
            }
        }
    }
    match matches.as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(*only)),
        many => Err(CommandError::AmbiguousTarget {
            target: target.to_string(),
            matches: many
                .iter()
                .map(|&(eidx, bidx)| map.entities[eidx].blocks[bidx].id.clone())
                .collect(),
        }),
    }
}

pub(crate) fn push_unique_id(list: &mut Vec<String>, id: String) {
    if !list.iter().any(|existing| existing == &id) {
        list.push(id);
    }
}

pub(crate) fn resolve_mutable_targets(
    map: &Map,
    target: &str,
) -> Result<TargetSelection, CommandError> {
    if let Some(i) = map.blocks.iter().position(|b| b.id == target) {
        return Ok(TargetSelection::world_block(i));
    }
    if let Some(i) = map.entities.iter().position(|e| e.id == target) {
        return Ok(TargetSelection::entity(i));
    }

    let block_exact: Vec<usize> = map
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(i, b)| (b.name.as_deref() == Some(target)).then_some(i))
        .collect();
    let entity_exact: Vec<usize> = map
        .entities
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (e.name.as_deref() == Some(target)).then_some(i))
        .collect();
    if block_exact.len() + entity_exact.len() == 1 {
        return Ok(TargetSelection {
            block_indices: block_exact,
            entity_indices: entity_exact,
            entity_blocks: Vec::new(),
        });
    }
    if block_exact.len() + entity_exact.len() > 1 {
        let mut matches: Vec<String> = block_exact
            .iter()
            .map(|&i| map.blocks[i].id.clone())
            .collect();
        matches.extend(entity_exact.iter().map(|&i| map.entities[i].id.clone()));
        return Err(CommandError::AmbiguousTarget {
            target: target.to_string(),
            matches,
        });
    }

    let prefix = format!("{target}.");
    let block_group: Vec<usize> = map
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with(&prefix))
                .then_some(i)
        })
        .collect();
    let entity_group: Vec<usize> = map
        .entities
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            e.name
                .as_deref()
                .is_some_and(|n| n.starts_with(&prefix))
                .then_some(i)
        })
        .collect();
    if !block_group.is_empty() || !entity_group.is_empty() {
        return Ok(TargetSelection {
            block_indices: block_group,
            entity_indices: entity_group,
            entity_blocks: Vec::new(),
        });
    }

    if let Some((eidx, bidx)) = find_entity_block(map, target)? {
        return Ok(TargetSelection::entity_block(eidx, bidx));
    }

    Err(CommandError::TargetNotFound {
        target: target.to_string(),
    })
}

pub(crate) fn find_single_block_index(map: &Map, target: &str) -> Result<usize, CommandError> {
    if let Some(i) = map.blocks.iter().position(|b| b.id == target) {
        return Ok(i);
    }
    let matches: Vec<usize> = map
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(i, b)| (b.name.as_deref() == Some(target)).then_some(i))
        .collect();
    match matches.as_slice() {
        [only] => Ok(*only),
        [] => Err(CommandError::TargetNotFound {
            target: target.to_string(),
        }),
        many => Err(CommandError::AmbiguousTarget {
            target: target.to_string(),
            matches: many.iter().map(|&i| map.blocks[i].id.clone()).collect(),
        }),
    }
}

pub(crate) fn find_single_entity_index(map: &Map, target: &str) -> Result<usize, CommandError> {
    if let Some(i) = map.entities.iter().position(|e| e.id == target) {
        return Ok(i);
    }
    let matches: Vec<usize> = map
        .entities
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (e.name.as_deref() == Some(target)).then_some(i))
        .collect();
    match matches.as_slice() {
        [only] => Ok(*only),
        [] => Err(CommandError::TargetNotFound {
            target: target.to_string(),
        }),
        many => Err(CommandError::AmbiguousTarget {
            target: target.to_string(),
            matches: many.iter().map(|&i| map.entities[i].id.clone()).collect(),
        }),
    }
}

pub(crate) fn build_block_from_spec(
    map: &Map,
    id: String,
    shape: &BlockSpec,
) -> Result<Block, CommandError> {
    match shape {
        BlockSpec::Box {
            origin,
            size,
            material,
        } => {
            let min = resolve_position(map, origin)?;
            let sz = finite_vec3(*size, "block")?;
            let mat = non_empty_or(material.as_deref(), DEFAULT_WALL_MATERIAL);
            Ok(Block::from_aabb(id, min, min + sz, mat)?)
        }
        BlockSpec::Bounds { min, max, material } => {
            let p_min = resolve_position(map, min)?;
            let p_max = resolve_position(map, max)?;
            let mat = non_empty_or(material.as_deref(), DEFAULT_WALL_MATERIAL);
            Ok(Block::from_aabb(id, p_min, p_max, mat)?)
        }
        BlockSpec::Faces { faces } => {
            let mut clean_faces = faces.clone();
            for face in &mut clean_faces {
                face.vmf_side_id = None;
            }
            Ok(Block {
                id,
                name: None,
                faces: clean_faces,
                visgroup_ids: Vec::new(),
                vmf_solid_id: None,
                editor_meta: None,
            })
        }
    }
}

pub(crate) fn validate_optional_name(
    map: &Map,
    name: Option<&str>,
    command: &'static str,
) -> Result<Option<String>, CommandError> {
    let Some(raw) = name else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CommandError::InvalidArgument {
            command,
            message: "name cannot be blank".to_string(),
            expected: "omit `name` or provide a non-empty string",
        });
    }
    ensure_name_unique(map, trimmed, None)?;
    Ok(Some(trimmed.to_string()))
}

pub(crate) fn ensure_name_unique(
    map: &Map,
    name: &str,
    ignore_id: Option<&str>,
) -> Result<(), CommandError> {
    let conflict_block = map
        .blocks
        .iter()
        .any(|b| b.name.as_deref() == Some(name) && Some(b.id.as_str()) != ignore_id);
    let conflict_entity = map
        .entities
        .iter()
        .any(|e| e.name.as_deref() == Some(name) && Some(e.id.as_str()) != ignore_id);
    if conflict_block || conflict_entity {
        return Err(CommandError::DuplicateName {
            name: name.to_string(),
        });
    }
    Ok(())
}

pub(crate) fn non_empty_or<'a>(opt: Option<&'a str>, default: &'a str) -> &'a str {
    opt.map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
}

pub(crate) fn parse_cardinal_dir(raw: &str) -> Result<DVec3, CommandError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "east" => Ok(DVec3::X),
        "west" => Ok(-DVec3::X),
        "north" => Ok(DVec3::Y),
        "south" => Ok(-DVec3::Y),
        "top" | "roof" => Ok(DVec3::Z),
        "bottom" | "floor" => Ok(-DVec3::Z),
        other => Err(CommandError::InvalidArgument {
            command: "texture",
            message: format!("unknown cardinal face `{other}`"),
            expected: r#""east" | "west" | "north" | "south" | "top" | "bottom" (or numeric index)"#,
        }),
    }
}

pub(crate) fn validate_optional_finite(
    val: Option<f64>,
    field: &'static str,
) -> Result<(), CommandError> {
    if let Some(v) = val
        && !v.is_finite()
    {
        return Err(CommandError::InvalidArgument {
            command: "texture",
            message: format!("`{field}` must be finite"),
            expected: "finite floating-point number",
        });
    }
    Ok(())
}

pub(crate) fn validate_optional_nonzero(
    val: Option<f64>,
    field: &'static str,
) -> Result<(), CommandError> {
    if let Some(v) = val
        && (!v.is_finite() || v.abs() <= 1e-6)
    {
        return Err(CommandError::InvalidArgument {
            command: "texture",
            message: format!("`{field}` must be finite and non-zero"),
            expected: "non-zero scale such as 0.25",
        });
    }
    Ok(())
}

pub(crate) fn format_origin(v: DVec3) -> String {
    format!("{} {} {}", fmt_num(v.x), fmt_num(v.y), fmt_num(v.z))
}

fn fmt_num(v: f64) -> String {
    let cleaned = if v.abs() < 1e-9 { 0.0 } else { v };
    let s = format!("{cleaned:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}
