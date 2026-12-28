//! Makes a restored map tight, so that the compiler of the game gets through.

use std::path::Path;

use glam::DVec3;
use omni_commands::{BlockSpec, Command, FaceSelector, PositionSpec};
use omni_map::{Entity, Map, find_hairline_gap};
use omni_source::NativeCompileProfile;

use crate::empires::{PlayRequest, PlaySummary};
use crate::rescue_project::CompilerTrial;
use crate::session::Session;

/// Every one of these costs one run of the compiler.
const MOST_CLOSED_GAPS: usize = 12;
const MOST_CURES: usize = 24;
/// One bad area portal often spoils its neighbors; after this many none is worth keeping.
const MOST_PORTALS_ONE_BY_ONE: usize = 8;
const EDGE_OF_THE_WORLD_HU: f64 = 16_384.0;
const BOX_WALL_HU: f64 = 32.0;

/// Objects that work the same wherever they are.
const WORK_ANYWHERE: &[&str] = &[
    "color_correction",
    "env_fog_controller",
    "env_global",
    "env_tonemap_controller",
    "env_wind",
    "filter_",
    "game_",
    "light_environment",
    "logic_",
    "math_",
    "point_clientcommand",
    "point_template",
    "shadow_control",
    "water_lod_control",
];

/// What was done to make the map tight.
#[derive(Default)]
struct Cures {
    gaps: usize,
    moved: usize,
    removed: usize,
    portals: usize,
}

/// Builds the map without light and closes every hole that shows up. Also returns what was done.
pub(crate) fn try_compiler(
    session: &mut Session,
    close_gaps: bool,
) -> Result<(CompilerTrial, Vec<String>), String> {
    let mut cures = Cures::default();
    let mut notes = Vec::new();
    let mut walls_are_tight = None;
    let trial = loop {
        let Some(result) = build(session) else {
            break CompilerTrial::NotTried;
        };
        let bad = bad_portals(session.map(), &result, cures.portals);
        if close_gaps && !bad.is_empty() {
            cures.portals += bad.len();
            let delete = bad.into_iter().map(|target| Command::Delete { target });
            apply(session, delete.collect())?;
            continue;
        }
        if !result.leaked {
            let closed_gaps = cures.gaps;
            break if result.success {
                CompilerTrial::Builds { closed_gaps }
            } else {
                CompilerTrial::Fails
            };
        }
        let tried = cures.moved + cures.removed;
        if !close_gaps || walls_are_tight == Some(false) {
            break CompilerTrial::Leaks;
        }
        let can_go_on = tried < MOST_CURES;
        if can_go_on && cure(session, &result, &mut cures)? {
            continue;
        }
        let tight = match walls_are_tight {
            // So many objects outside mean that a part of the map is open.
            _ if !can_go_on => false,
            Some(tight) => tight,
            None => is_tight_without_objects(session)?,
        };
        walls_are_tight = Some(tight);
        let outside = object_at_end(session.map(), &result);
        if let Some(object) = outside.filter(|_| tight) {
            let target = object.id.clone();
            apply(session, vec![Command::Delete { target }])?;
            cures.removed += 1;
        } else {
            walls_are_tight = Some(false);
            let hole = result.leak_points.first().copied().unwrap_or_default();
            let Some(walls) = box_around(session.map()) else {
                break CompilerTrial::Leaks;
            };
            apply(session, walls)?;
            let [x, y, z] = hole.map(|v| v.round());
            notes.push(format!(
                "There is a hole in the outer walls, seen from outside near ({x} {y} {z}). A closed \
                 box around the map keeps it tight; it runs faster once the hole is closed."
            ));
        }
    };
    session.save().map_err(|e| e.to_string())?;
    for (count, done) in [
        (cures.moved, "object(s) outside the walls are moved inside."),
        (cures.removed, "object(s) outside the walls are left out."),
        (
            cures.portals,
            "area portal(s) that do not close an opening are left out.",
        ),
    ] {
        if count > 0 {
            notes.push(format!("{count} {done}"));
        }
    }
    Ok((trial, notes))
}

fn build(session: &mut Session) -> Option<PlaySummary> {
    let request = PlayRequest {
        profile: Some(NativeCompileProfile::VbspOnly),
        auto_pak: false,
        deploy: false,
        ..PlayRequest::default()
    };
    session.play(&request).ok()
}

fn apply(session: &mut Session, commands: Vec<Command>) -> Result<(), String> {
    session.apply(&commands).map_err(|e| e.to_string())?;
    Ok(())
}

/// Does what is sure to be right: closes a hairline gap or moves an object that works anywhere.
fn cure(session: &mut Session, result: &PlaySummary, cures: &mut Cures) -> Result<bool, String> {
    let map = session.map();
    let gap = find_hairline_gap(map, &result.leak_points);
    if let Some(gap) = gap.filter(|_| cures.gaps < MOST_CLOSED_GAPS) {
        let close = Command::ExtrudeFace {
            target: gap.block_id,
            face: FaceSelector::Index(gap.face_index),
            delta: gap.distance,
            texture_lock: true,
            scale_lock: false,
        };
        cures.gaps += 1;
        apply(session, vec![close])?;
        return Ok(true);
    }
    if let Some(object) = object_at_end(map, result) {
        let class = object.classname.to_ascii_lowercase();
        let anywhere = WORK_ANYWHERE.iter().any(|start| class.starts_with(start));
        let inside = map.entities.iter().find(|e| stays_inside(e));
        let Some(inside) = inside.and_then(Entity::origin).filter(|_| anywhere) else {
            return Ok(false);
        };
        let place = inside + DVec3::Z * (40.0 + (cures.moved % 4) as f64 * 4.0);
        let moved = Command::Move {
            target: object.id.clone(),
            delta: None,
            to: Some(PositionSpec::Absolute(place.to_array())),
            texture_lock: false,
        };
        cures.moved += 1;
        apply(session, vec![moved])?;
        return Ok(true);
    }
    Ok(false)
}

/// Area portals the compiler stops at because they do not close an opening, `gone` of which are
/// removed already: those the leak line runs through, or else the one its message names.
fn bad_portals(map: &Map, result: &PlaySummary, gone: usize) -> Vec<String> {
    let log = std::fs::read(result.vmf_path.with_extension("log")).unwrap_or_default();
    let log = String::from_utf8_lossy(&log);
    let message = ": areaportal brush doesn't touch two areas";
    let Some((before, _)) = log.split_once(message) else {
        return Vec::new();
    };
    let is_portal = |e: &&Entity| e.classname.starts_with("func_areaportal");
    let portals: Vec<&Entity> = map.entities.iter().filter(is_portal).collect();
    let id = |e: &&Entity| e.id.clone();
    if gone >= MOST_PORTALS_ONE_BY_ONE {
        return portals.iter().map(id).collect();
    }
    let mut crossed = portals
        .iter()
        .filter(|e| runs_through(&result.leak_points, e));
    if let Some(portal) = crossed.next() {
        return vec![portal.id.clone()];
    }
    let number = before.rsplit(' ').next().unwrap_or_default();
    let named = portal_with_brush(&result.vmf_path, number).and_then(|i| portals.get(i));
    named.map(id).into_iter().collect()
}

fn runs_through(line: &[[f64; 3]], portal: &Entity) -> bool {
    let boxes = portal.blocks.iter().filter_map(|b| b.bounds().ok());
    boxes.into_iter().any(|b| {
        let (min, max) = (b.min - DVec3::ONE, b.max + DVec3::ONE);
        line.windows(2).any(|way| {
            let (from, to) = (DVec3::from_array(way[0]), DVec3::from_array(way[1]));
            let steps = (from.distance(to) / 4.0).ceil().clamp(1.0, 4096.0);
            (0..=steps as usize).any(|i| {
                let p = from.lerp(to, i as f64 / steps);
                p.clamp(min, max) == p
            })
        })
    })
}

/// Which of the area portals in a `.vmf` has the brush with this number.
fn portal_with_brush(vmf: &Path, number: &str) -> Option<usize> {
    let text = std::fs::read_to_string(vmf).ok()?;
    let id = format!("\"id\" \"{number}\"");
    let (mut portals, mut in_solid, mut is_portal) = (0, false, false);
    for line in text.lines().map(str::trim) {
        match line {
            "entity" => is_portal = false,
            "solid" => in_solid = true,
            "side" => in_solid = false,
            _ if line.starts_with("\"classname\" \"func_areaportal") => {
                (is_portal, portals) = (true, portals + 1);
            }
            _ if in_solid && is_portal && line == id => return usize::checked_sub(portals, 1),
            _ => {}
        }
    }
    None
}

/// The leak line of the compiler ends at the object that sees the void.
fn object_at_end<'a>(map: &'a Map, result: &PlaySummary) -> Option<&'a Entity> {
    let ends = [result.leak_points.last()?, result.leak_points.first()?];
    let points = map.entities.iter().filter(|e| e.blocks.is_empty());
    let mut near = points.filter(|e| {
        let at = e.origin();
        at.is_some_and(|at| {
            ends.iter()
                .any(|end| at.distance(DVec3::from_array(**end)) < 1.0)
        })
    });
    near.next()
}

/// Starts and bases of the teams are always inside the map.
fn stays_inside(e: &Entity) -> bool {
    let class = e.classname.to_ascii_lowercase();
    let own = ["info_player", "commander", "barracks"];
    e.blocks.is_empty() && own.iter().any(|part| class.contains(part))
}

/// Builds the map with nothing but the starts in it: if that leaks, the walls have a hole.
fn is_tight_without_objects(session: &mut Session) -> Result<bool, String> {
    let points = session
        .map()
        .entities
        .iter()
        .filter(|e| e.blocks.is_empty());
    let (inside, others): (Vec<&Entity>, Vec<&Entity>) = points.partition(|e| stays_inside(e));
    if inside.is_empty() || others.is_empty() {
        return Ok(false);
    }
    let delete = |e: &&Entity| Command::Delete {
        target: e.id.clone(),
    };
    let commands = others.iter().map(delete).collect();
    apply(session, commands)?;
    let result = build(session);
    session.undo().map_err(|e| e.to_string())?;
    Ok(result.is_some_and(|r| !r.leaked))
}

/// Six walls with sky around everything there is.
fn box_around(map: &Map) -> Option<Vec<Command>> {
    let own = map.entities.iter().flat_map(|e| &e.blocks);
    let bounds = map.blocks.iter().chain(own).filter_map(|b| b.bounds().ok());
    let points = map.entities.iter().filter_map(Entity::origin);
    let (mut min, mut max) = (DVec3::INFINITY, DVec3::NEG_INFINITY);
    for (low, high) in bounds.map(|b| (b.min, b.max)).chain(points.map(|p| (p, p))) {
        min = min.min(low);
        max = max.max(high);
    }
    let edge = DVec3::splat(EDGE_OF_THE_WORLD_HU - BOX_WALL_HU);
    let min = (min - 16.0).floor().max(-edge);
    let max = (max + 16.0).ceil().min(edge);
    if min.cmpge(max).any() {
        return None;
    }
    let (outer_min, outer_max) = (min - BOX_WALL_HU, max + BOX_WALL_HU);
    let mut walls = Vec::new();
    for axis in 0..3 {
        for (name, from, to) in [
            ("low", outer_min[axis], min[axis]),
            ("high", max[axis], outer_max[axis]),
        ] {
            let (mut low, mut high) = (outer_min, outer_max);
            low[axis] = from;
            high[axis] = to;
            walls.push(Command::Block {
                name: Some(format!("outer_box_{}_{name}", ["x", "y", "z"][axis])),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::Absolute(low.to_array()),
                    max: PositionSpec::Absolute(high.to_array()),
                    material: Some("TOOLS/TOOLSSKYBOX".to_owned()),
                },
            });
        }
    }
    Some(walls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_portal_the_compiler_names_is_found() {
        let portal = |id: u32| {
            format!(
                "entity\n{{\n\"id\" \"9{id}\"\n\"classname\" \"func_areaportal\"\nsolid\n{{\n\"id\" \"{id}\"\nside\n{{\n\"id\" \"5\"\n}}\n}}\n}}\n"
            )
        };
        let vmf = std::env::temp_dir().join(format!("omni_portals_{}.vmf", std::process::id()));
        std::fs::write(&vmf, portal(5) + &portal(7)).unwrap();
        let found = ["5", "7", "8"].map(|number| portal_with_brush(&vmf, number));
        std::fs::remove_file(&vmf).unwrap();
        assert_eq!(found, [Some(0), Some(1), None]);
    }

    #[test]
    fn a_leak_line_crosses_only_the_portal_in_its_way() {
        let portal = |x: f64| {
            let (min, max) = (DVec3::new(x, -64.0, 0.0), DVec3::new(x + 8.0, 64.0, 128.0));
            let mut e = Entity::point("p", "func_areaportal");
            let block = omni_map::Block::from_aabb("b", min, max, "TOOLS/TOOLSAREAPORTAL");
            e.blocks.push(block.unwrap());
            e
        };
        let line = [[0.0, 0.0, 64.0], [300.0, 0.0, 64.0]];
        assert!(runs_through(&line, &portal(200.0)));
        assert!(!runs_through(&line, &portal(400.0)));
    }
}
