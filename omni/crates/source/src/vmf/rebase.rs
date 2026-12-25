//! Coordinate rebasing, bounds normalization, and Hammer-ID entity re-matching (Raum 1).

use glam::DVec3;
use omni_map::{Aabb, Entity, Map};
use serde::{Deserialize, Serialize};

use super::VmfError;

const DEFAULT_REBASE_GRID_HU: f64 = 16.0;

/// Compact identifying snapshot of an entity for smart re-matching after external Hammer edits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityFingerprint {
    pub id: String,
    pub classname: String,
    pub origin: Option<[f64; 3]>,
    pub model: String,
    pub targetname: String,
}

impl EntityFingerprint {
    pub fn from_entity(ent: &Entity) -> Self {
        let model = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("model"))
            .map(|(_, v)| v.trim().replace('\\', "/").to_ascii_lowercase())
            .unwrap_or_default();
        let targetname = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("targetname"))
            .map(|(_, v)| v.trim().to_owned())
            .unwrap_or_default();
        Self {
            id: ent.id.clone(),
            classname: ent.classname.clone(),
            origin: ent.origin().map(|v| [v.x, v.y, v.z]),
            model,
            targetname,
        }
    }
}

/// Ranked candidate match for an orphaned entity fingerprint in a reloaded base VMF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RebaseMatch {
    pub old_id: String,
    pub new_id: String,
    pub distance_hu: f64,
    pub confidence: f64,
}

/// Translate every world block and entity (point and brush) in `map` by `delta` Hammer Units.
pub fn rebase_map_origin(map: &mut Map, delta: DVec3) -> Result<(), VmfError> {
    if !delta.is_finite() {
        return Err(VmfError::InvalidFormat(
            "rebase delta must be finite".to_owned(),
        ));
    }
    if delta.length_squared() == 0.0 {
        return Ok(());
    }
    for block in &mut map.blocks {
        block.translate(delta);
    }
    for entity in &mut map.entities {
        entity.translate(delta);
    }
    Ok(())
}

/// Compute the combined world-space AABB across all world and brush-entity solids in `map`.
pub fn map_geometry_bounds(map: &Map) -> Option<Aabb> {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for blk in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        if let Ok(b) = blk.bounds() {
            min = min.min(b.min);
            max = max.max(b.max);
            any = true;
        }
    }
    any.then_some(Aabb { min, max })
}

/// Shift `map` onto a 16-HU grid-aligned origin if any geometry exceeds `[-max_abs_coord, max_abs_coord]`.
///
/// Returns the applied translation vector (`DVec3::ZERO` if already within bounds).
pub fn normalize_map_bounds(map: &mut Map, max_abs_coord: f64) -> Result<DVec3, VmfError> {
    if !max_abs_coord.is_finite() || max_abs_coord <= 0.0 {
        return Err(VmfError::InvalidFormat(
            "max_abs_coord must be positive and finite".to_owned(),
        ));
    }
    let Some(bounds) = map_geometry_bounds(map) else {
        return Ok(DVec3::ZERO);
    };
    let max_abs = bounds
        .min
        .abs()
        .max_element()
        .max(bounds.max.abs().max_element());
    if max_abs <= max_abs_coord {
        return Ok(DVec3::ZERO);
    }

    let size = bounds.size();
    let max_span = max_abs_coord * 2.0;
    if size.x > max_span || size.y > max_span || size.z > max_span {
        return Err(VmfError::InvalidFormat(format!(
            "map span ({:.1} x {:.1} x {:.1} HU) exceeds maximum allowed span ({:.1} HU)",
            size.x, size.y, size.z, max_span
        )));
    }

    let center = bounds.center();
    let snapped = DVec3::new(
        (center.x / DEFAULT_REBASE_GRID_HU).round() * DEFAULT_REBASE_GRID_HU,
        (center.y / DEFAULT_REBASE_GRID_HU).round() * DEFAULT_REBASE_GRID_HU,
        (center.z / DEFAULT_REBASE_GRID_HU).round() * DEFAULT_REBASE_GRID_HU,
    );
    let delta = -snapped;
    rebase_map_origin(map, delta)?;

    if let Some(after) = map_geometry_bounds(map) {
        let after_max = after
            .min
            .abs()
            .max_element()
            .max(after.max.abs().max_element());
        if after_max > max_abs_coord {
            return Err(VmfError::InvalidFormat(format!(
                "normalized map still exceeds ±{max_abs_coord:.1} HU (max={after_max:.1} HU)"
            )));
        }
    }
    Ok(delta)
}

/// Propose deterministic 1-to-1 re-matches for orphaned entity fingerprints against `reloaded`
/// within `search_radius_hu` (default `32.0` HU in Hammer++ Smart Rebase).
pub fn propose_entity_rematches(
    orphans: &[EntityFingerprint],
    reloaded: &Map,
    search_radius_hu: f64,
) -> Vec<RebaseMatch> {
    let candidates: Vec<EntityFingerprint> = reloaded
        .entities
        .iter()
        .map(EntityFingerprint::from_entity)
        .collect();
    let mut used = vec![false; candidates.len()];
    let mut matches = Vec::new();

    for orphan in orphans {
        let mut best: Option<(usize, f64, f64)> = None;
        for (idx, cand) in candidates.iter().enumerate() {
            if used[idx] || !cand.classname.eq_ignore_ascii_case(&orphan.classname) {
                continue;
            }
            let dist = match (orphan.origin, cand.origin) {
                (Some(a), Some(b)) => DVec3::from_array(a).distance(DVec3::from_array(b)),
                (None, None) => 0.0,
                _ => continue,
            };
            if dist > search_radius_hu {
                continue;
            }
            let mut score = 1.0 - (dist / search_radius_hu.max(1.0)) * 0.5;
            if !orphan.model.is_empty() && orphan.model == cand.model {
                score += 0.25;
            }
            if !orphan.targetname.is_empty() && orphan.targetname == cand.targetname {
                score += 0.25;
            }
            let confidence = score.min(1.0);
            if best.is_none_or(|(_, _, bc)| confidence > bc) {
                best = Some((idx, dist, confidence));
            }
        }
        if let Some((idx, distance_hu, confidence)) = best {
            used[idx] = true;
            matches.push(RebaseMatch {
                old_id: orphan.id.clone(),
                new_id: candidates[idx].id.clone(),
                distance_hu,
                confidence,
            });
        }
    }
    matches
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_map::Block;

    #[test]
    fn rebases_and_normalizes_shifted_map_onto_grid() {
        let mut map = Map::new();
        map.blocks.push(
            Block::from_aabb(
                "b1",
                DVec3::new(20_000.0, 20_000.0, 0.0),
                DVec3::new(20_256.0, 20_256.0, 128.0),
                "DEV/DEV_MEASUREGENERIC01B",
            )
            .unwrap(),
        );
        map.entities
            .push(Entity::point("l1", "light").with_property("origin", "20128 20128 64"));

        let delta = normalize_map_bounds(&mut map, 16_352.0).expect("normalize");
        assert!(delta.x < -19_000.0 && delta.y < -19_000.0);
        let bounds = map_geometry_bounds(&map).expect("bounds");
        assert!(bounds.max.abs().max_element() <= 256.0);
        let origin = map.entities[0].origin().expect("light origin");
        assert!(origin.abs().max_element() <= 128.0);
    }

    #[test]
    fn rematches_shifted_entity_fingerprint_within_radius() {
        let mut reloaded = Map::new();
        reloaded.entities.push(
            Entity::point("e-new-42", "light")
                .with_property("origin", "104 200 64")
                .with_property("targetname", "lamp_main"),
        );
        let orphan = EntityFingerprint {
            id: "e-old-7".to_owned(),
            classname: "light".to_owned(),
            origin: Some([100.0, 200.0, 64.0]),
            model: String::new(),
            targetname: "lamp_main".to_owned(),
        };
        let found = propose_entity_rematches(&[orphan], &reloaded, 32.0);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].new_id, "e-new-42");
        assert!((found[0].distance_hu - 4.0).abs() < 1e-6);
    }
}
