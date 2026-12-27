//! Pivot of brush entities that tumble or turn.
//!
//! The game turns a brush entity around its `origin`. Without one that is the middle of the map:
//! a tumbling body far from there swings its origin out of the map, the game ignores its position
//! and players see it freeze or never see it at all.

use glam::DVec3;

use crate::model::Entity;

const TURNING_CLASSES: [&str; 8] = [
    "func_physbox",
    "func_physbox_multiplayer",
    "func_pushable",
    "func_rotating",
    "func_door_rotating",
    "func_rot_button",
    "momentary_rot_button",
    "func_pendulum",
];
const ORIGIN_BRUSH: &str = "tools/toolsorigin";

/// Pivot the build has to add, or `None` if the entity does not turn or already has one.
pub fn missing_pivot(entity: &Entity) -> Option<DVec3> {
    let class = entity.classname.trim();
    let turns = TURNING_CLASSES
        .iter()
        .any(|c| c.eq_ignore_ascii_case(class));
    if !turns || entity.blocks.is_empty() || entity.origin().is_some() {
        return None;
    }
    let mut faces = entity.blocks.iter().flat_map(|b| &b.faces);
    if faces.any(|f| {
        f.material
            .replace('\\', "/")
            .eq_ignore_ascii_case(ORIGIN_BRUSH)
    }) {
        return None;
    }
    let (mut lo, mut hi) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for bounds in entity.blocks.iter().filter_map(|b| b.bounds().ok()) {
        lo = lo.min(bounds.min);
        hi = hi.max(bounds.max);
    }
    let middle = ((lo + hi) * 0.5).round();
    middle.is_finite().then_some(middle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Block;

    fn body(class: &str, material: &str) -> Entity {
        let (lo, hi) = (
            DVec3::new(-6400.0, -7300.0, 460.0),
            DVec3::new(-6200.0, -7100.0, 540.0),
        );
        let mut entity = Entity::point("e1", class);
        entity
            .blocks
            .push(Block::from_aabb("b1", lo, hi, material).unwrap());
        entity
    }

    #[test]
    fn bodies_that_turn_get_their_own_middle() {
        let middle = Some(DVec3::new(-6300.0, -7200.0, 500.0));
        assert_eq!(missing_pivot(&body("func_physbox", "METAL/A")), middle);
        assert_eq!(missing_pivot(&body("FUNC_ROTATING", "METAL/A")), middle);
    }

    #[test]
    fn pivots_the_mapper_chose_and_still_entities_stay() {
        assert_eq!(missing_pivot(&body("func_brush", "METAL/A")), None);
        assert_eq!(
            missing_pivot(&body("func_rotating", "TOOLS/TOOLSORIGIN")),
            None
        );
        let chosen = body("func_physbox", "METAL/A").with_property("origin", "1 2 3");
        assert_eq!(missing_pivot(&chosen), None);
    }
}
