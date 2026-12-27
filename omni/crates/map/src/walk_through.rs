//! Which brush entities does the game let everybody walk, shoot and build through?

use crate::model::Entity;

/// True when players, vehicles, bullets and commander buildings pass through this brush entity,
/// although its class is normally solid: `func_brush` with `Solidity 1` (never solid) and moving
/// brushes with the "Not Solid" / "Passable" spawnflag, for example a rolling wall of sand or fog.
#[must_use]
pub fn is_walk_through_brush_entity(ent: &Entity) -> bool {
    const NOT_SOLID: u32 = 8;
    let prop = |key: &str| {
        ent.properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.trim())
    };
    match ent.classname.trim().to_ascii_lowercase().as_str() {
        "func_brush" => prop("Solidity") == Some("1"),
        "func_movelinear" | "func_door" | "func_door_rotating" | "func_tracktrain"
        | "func_tanktrain" | "func_train" => prop("spawnflags")
            .and_then(|v| v.parse::<u32>().ok())
            .is_some_and(|flags| flags & NOT_SOLID != 0),
        _ => false,
    }
}
