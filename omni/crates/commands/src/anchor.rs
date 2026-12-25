use glam::DVec3;
use omni_map::{Aabb, Entity, Map};

use crate::command::PositionSpec;
use crate::error::CommandError;
use crate::targets::find_entity_block;

/// Canonical English anchor names accepted after `<target>.`.
pub const VALID_ANCHORS: &[&str] = &[
    "east", "west", "north", "south", "top", "roof", "bottom", "floor", "center", "min", "max",
];

/// Resolves a `PositionSpec` against the current `Map` state into exact `f64` coordinates.
pub(crate) fn resolve_position(map: &Map, spec: &PositionSpec) -> Result<DVec3, CommandError> {
    match spec {
        PositionSpec::Absolute(coords) => finite_vec3(*coords, "position"),
        PositionSpec::AnchorString(raw) => {
            let (expr, inline_offset) = split_inline_offset(raw)?;
            let base = resolve_anchor_expr(map, expr)?;
            Ok(base + inline_offset)
        }
        PositionSpec::AnchorOffset { anchor, offset } => {
            let off = finite_vec3(*offset, "anchor offset")?;
            let (expr, inline_offset) = split_inline_offset(anchor)?;
            let base = resolve_anchor_expr(map, expr)?;
            Ok(base + inline_offset + off)
        }
    }
}

pub(crate) fn finite_vec3(coords: [f64; 3], context: &'static str) -> Result<DVec3, CommandError> {
    let v = DVec3::from_array(coords);
    if !v.is_finite() {
        return Err(CommandError::InvalidArgument {
            command: context,
            message: "coordinates must be finite numbers".to_string(),
            expected: "[x, y, z] with finite f64 values",
        });
    }
    Ok(v)
}

fn split_inline_offset(raw: &str) -> Result<(&str, DVec3), CommandError> {
    let trimmed = raw.trim();
    if let Some((lhs, rhs)) = trimmed.split_once('+') {
        let offset = parse_bracket_vec3(rhs.trim(), trimmed)?;
        Ok((lhs.trim(), offset))
    } else {
        Ok((trimmed, DVec3::ZERO))
    }
}

fn parse_bracket_vec3(s: &str, full_expr: &str) -> Result<DVec3, CommandError> {
    let inner = s
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .ok_or_else(|| CommandError::InvalidAnchor {
            expr: full_expr.to_string(),
            reason: "inline offset must look like `+ [dx, dy, dz]`".to_string(),
        })?;
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(CommandError::InvalidAnchor {
            expr: full_expr.to_string(),
            reason: "inline offset must have exactly 3 comma-separated numbers".to_string(),
        });
    }
    let mut vals = [0.0f64; 3];
    for (idx, part) in parts.iter().enumerate() {
        let parsed: f64 = part.parse().map_err(|_| CommandError::InvalidAnchor {
            expr: full_expr.to_string(),
            reason: format!("invalid number `{part}` in inline offset"),
        })?;
        if !parsed.is_finite() {
            return Err(CommandError::InvalidAnchor {
                expr: full_expr.to_string(),
                reason: "inline offset numbers must be finite".to_string(),
            });
        }
        vals[idx] = parsed;
    }
    Ok(DVec3::from_array(vals))
}

fn resolve_anchor_expr(map: &Map, raw_expr: &str) -> Result<DVec3, CommandError> {
    let cleaned = raw_expr.trim().strip_prefix('#').unwrap_or(raw_expr.trim());
    let Some((target, anchor_raw)) = cleaned.rsplit_once('.') else {
        return Err(CommandError::InvalidAnchor {
            expr: raw_expr.to_string(),
            reason: "missing `.` separating target and anchor".to_string(),
        });
    };
    let target = target.trim();
    let anchor = anchor_raw.trim().to_ascii_lowercase();
    if target.is_empty() || anchor.is_empty() {
        return Err(CommandError::InvalidAnchor {
            expr: raw_expr.to_string(),
            reason: "both target and anchor must be non-empty".to_string(),
        });
    }
    if !VALID_ANCHORS.contains(&anchor.as_str()) {
        return Err(CommandError::InvalidAnchor {
            expr: raw_expr.to_string(),
            reason: format!("unknown anchor `{anchor}`"),
        });
    }

    let bounds = resolve_target_bounds(map, target)?;
    Ok(sample_aabb_anchor(bounds, &anchor))
}

pub(crate) fn sample_aabb_anchor(bounds: Aabb, anchor: &str) -> DVec3 {
    let c = bounds.center();
    match anchor {
        "east" => DVec3::new(bounds.max.x, c.y, c.z),
        "west" => DVec3::new(bounds.min.x, c.y, c.z),
        "north" => DVec3::new(c.x, bounds.max.y, c.z),
        "south" => DVec3::new(c.x, bounds.min.y, c.z),
        "top" | "roof" => DVec3::new(c.x, c.y, bounds.max.z),
        "bottom" | "floor" => DVec3::new(c.x, c.y, bounds.min.z),
        "center" => c,
        "min" => bounds.min,
        "max" => bounds.max,
        _ => c,
    }
}

/// Computes the world-space `Aabb` for a block, entity, or named group prefix (`<target>.*`).
pub(crate) fn resolve_target_bounds(map: &Map, target: &str) -> Result<Aabb, CommandError> {
    // 1. Exact block ID.
    if let Some(block) = map.blocks.iter().find(|b| b.id == target) {
        return Ok(block.bounds()?);
    }

    // 2. Exact entity ID.
    if let Some(entity) = map.entities.iter().find(|e| e.id == target) {
        return entity_bounds(entity, target);
    }

    // 3. Exact block or entity name.
    let mut name_bounds: Vec<(String, Aabb)> = Vec::new();
    for block in &map.blocks {
        if block.name.as_deref() == Some(target) {
            name_bounds.push((block.id.clone(), block.bounds()?));
        }
    }
    for entity in &map.entities {
        if entity.name.as_deref() == Some(target) {
            name_bounds.push((entity.id.clone(), entity_bounds(entity, target)?));
        }
    }
    if name_bounds.len() == 1 {
        return Ok(name_bounds[0].1);
    }
    if name_bounds.len() > 1 {
        return Err(CommandError::AmbiguousTarget {
            target: target.to_string(),
            matches: name_bounds.into_iter().map(|(id, _)| id).collect(),
        });
    }

    // 4. Named group prefix (`<target>.*`, e.g. `room1` -> `room1.floor`, `room1.east`, ...).
    let prefix = format!("{target}.");
    let mut acc: Option<Aabb> = None;
    for block in &map.blocks {
        if block
            .name
            .as_deref()
            .is_some_and(|n| n.starts_with(&prefix))
        {
            acc = Some(union_aabb(acc, block.bounds()?));
        }
    }
    for entity in &map.entities {
        if entity
            .name
            .as_deref()
            .is_some_and(|n| n.starts_with(&prefix))
            && let Ok(b) = entity_bounds(entity, target)
        {
            acc = Some(union_aabb(acc, b));
        }
    }

    if let Some(b) = acc {
        return Ok(b);
    }

    if let Some((eidx, bidx)) = find_entity_block(map, target)? {
        return Ok(map.entities[eidx].blocks[bidx].bounds()?);
    }

    Err(CommandError::TargetNotFound {
        target: target.to_string(),
    })
}

pub(crate) fn entity_bounds(entity: &Entity, target: &str) -> Result<Aabb, CommandError> {
    if !entity.blocks.is_empty() {
        let mut acc: Option<Aabb> = None;
        for block in &entity.blocks {
            acc = Some(union_aabb(acc, block.bounds()?));
        }
        return Ok(acc.expect("entity.blocks is non-empty"));
    }
    let origin = entity.origin().ok_or_else(|| CommandError::InvalidAnchor {
        expr: target.to_string(),
        reason: format!(
            "entity `{}` has no valid `origin` or brush blocks",
            entity.id
        ),
    })?;
    Ok(Aabb::new(origin, origin)?)
}

fn union_aabb(acc: Option<Aabb>, next: Aabb) -> Aabb {
    match acc {
        None => next,
        Some(prev) => Aabb {
            min: prev.min.min(next.min),
            max: prev.max.max(next.max),
        },
    }
}
