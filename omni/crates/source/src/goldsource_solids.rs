//! Turns the tree of an old map back into blocks. Such a map no longer knows the blocks it was
//! made of: every solid leaf of the tree becomes one, cut further where the texture changes.

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::Plane;

use crate::convex_cell::{Cell, Side, area, edges, in_front, overlap};
use crate::goldsource_level::{EMPTY, LAVA, Level, SKY, SLIME, SOLID, WATER};

/// The compiler takes 8192 blocks at most.
const MOST_CELLS: usize = 7400;
const MOST_CUTS: usize = 24;
const LEAST_AREA: f64 = 1.0;
const AROUND: f64 = 16.0;

pub(crate) struct Solid {
    pub contents: i32,
    pub sides: Vec<(Plane, SideLook)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SideLook {
    Hidden,
    /// Can be seen, but the map has no surface there.
    Bare,
    Look(usize),
}

/// Surfaces of one part of the map by their distance.
struct Surfaces<'a> {
    level: &'a Level<'a>,
    by_distance: BTreeMap<i64, Vec<usize>>,
}

impl Surfaces<'_> {
    /// Surfaces on this side, with the part of them that lies on it.
    fn on(&self, side: &Side) -> Vec<(usize, Vec<DVec3>)> {
        let key = side.plane.distance.round() as i64;
        let near = self.by_distance.range(key - 1..=key + 1);
        let mut out = Vec::new();
        for &i in near.flat_map(|(_, list)| list) {
            let Some(Some(surface)) = self.level.surfaces.get(i) else {
                continue;
            };
            let fits = surface.normal.dot(side.plane.normal) > 0.9999
                && (surface.distance - side.plane.distance).abs() < 0.1;
            if fits {
                let shared = overlap(&side.outline, &surface.outline, side.plane.normal);
                if area(&shared) > LEAST_AREA {
                    out.push((surface.look, shared));
                }
            }
        }
        out
    }
}

/// All blocks of part `number` of the map.
pub(crate) fn solids_of(level: &Level<'_>, number: usize) -> Vec<Solid> {
    let Some(part) = level.parts.get(number) else {
        return Vec::new();
    };
    let mut by_distance: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for i in part.surfaces.clone().take(level.surfaces.len()) {
        if let Some(Some(surface)) = level.surfaces.get(i) {
            let key = surface.distance.round() as i64;
            by_distance.entry(key).or_default().push(i);
        }
    }
    let surfaces = Surfaces { level, by_distance };
    let around = DVec3::splat(if number == 0 { AROUND } else { 1.0 });
    let whole = Cell::from_box(part.min - around, part.max + around);
    let mut out = Vec::new();
    for (cell, contents) in filled_cells(level, part.root, whole) {
        let seen: Vec<bool> = cell
            .sides
            .iter()
            .map(|side| is_seen(level, part.root, side, contents))
            .collect();
        if !seen.contains(&true) {
            continue;
        }
        if matches!(contents, WATER | SLIME | LAVA) {
            let look = |(side, seen): (&Side, &bool)| {
                let on = surfaces.on(side).first().map(|s| SideLook::Look(s.0));
                let look = if *seen && side.plane.normal.z > 0.7 {
                    on.unwrap_or(SideLook::Bare)
                } else {
                    SideLook::Hidden
                };
                (side.plane, look)
            };
            let sides = cell.sides.iter().zip(&seen).map(look).collect();
            out.push(Solid { contents, sides });
            continue;
        }
        cut_by_texture(&surfaces, cell, contents, part.root, &mut out);
    }
    out
}

/// Every leaf that is not empty, as a cell.
fn filled_cells(level: &Level<'_>, root: i32, whole: Cell) -> Vec<(Cell, i32)> {
    let mut out = Vec::new();
    let mut open = vec![(root, whole)];
    let mut visited = vec![false; level.nodes.len()];
    while let Some((at, cell)) = open.pop() {
        let Ok(i) = usize::try_from(at) else {
            let contents = level.contents(at);
            if contents != EMPTY {
                out.push((cell, contents));
            }
            continue;
        };
        let Some(node) = level.nodes.get(i).filter(|_| !visited[i]) else {
            continue;
        };
        visited[i] = true;
        let (front, back) = cell.split(node.normal, node.distance);
        open.extend(back.map(|cell| (node.children[1], cell)));
        open.extend(front.map(|cell| (node.children[0], cell)));
    }
    out
}

/// Whether anybody could see this side of a cell filled with `contents`.
fn is_seen(level: &Level<'_>, root: i32, side: &Side, contents: i32) -> bool {
    let lifted = side.outline.iter().map(|p| *p + side.plane.normal * 0.1);
    let mut open = vec![(root, lifted.collect::<Vec<_>>())];
    let mut steps = 0;
    while let Some((at, outline)) = open.pop() {
        steps += 1;
        if outline.len() < 3 || area(&outline) < LEAST_AREA || steps > 100_000 {
            continue;
        }
        let Ok(i) = usize::try_from(at) else {
            let other = level.contents(at);
            let open_space = match contents {
                WATER | SLIME | LAVA => other == EMPTY,
                _ => !matches!(other, SOLID | SKY),
            };
            if open_space {
                return true;
            }
            continue;
        };
        let Some(node) = level.nodes.get(i) else {
            continue;
        };
        let front = in_front(&outline, node.normal, node.distance);
        let back = in_front(&outline, -node.normal, -node.distance);
        open.push((node.children[0], front));
        open.push((node.children[1], back));
    }
    false
}

/// A block has one texture per side, so a cell with more of them on a side is cut in pieces.
fn cut_by_texture(
    surfaces: &Surfaces<'_>,
    cell: Cell,
    contents: i32,
    root: i32,
    out: &mut Vec<Solid>,
) {
    let level = surfaces.level;
    let mut open = vec![(cell, MOST_CUTS)];
    while let Some((cell, cuts)) = open.pop() {
        let on: Vec<_> = cell.sides.iter().map(|side| surfaces.on(side)).collect();
        let cut = if cuts > 0 && contents != SKY && out.len() + open.len() < MOST_CELLS {
            let mut sides = cell.sides.iter().zip(&on);
            sides.find_map(|(side, on)| best_cut(level, side, on))
        } else {
            None
        };
        if let Some((normal, distance)) = cut {
            let (front, back) = cell.split(normal, distance);
            open.extend([back, front].into_iter().flatten().map(|c| (c, cuts - 1)));
            continue;
        }
        let look = |(side, on): (&Side, &Vec<(usize, Vec<DVec3>)>)| {
            let largest = on.iter().max_by(|a, b| area(&a.1).total_cmp(&area(&b.1)));
            let look = match largest {
                Some((look, _)) => SideLook::Look(*look),
                None if is_seen(level, root, side, contents) => SideLook::Bare,
                None => SideLook::Hidden,
            };
            (side.plane, look)
        };
        let sides = cell.sides.iter().zip(&on).map(look).collect();
        out.push(Solid { contents, sides });
    }
}

/// The edge of a surface that separates the textures on a side best.
fn best_cut(level: &Level<'_>, side: &Side, on: &[(usize, Vec<DVec3>)]) -> Option<(DVec3, f64)> {
    let look_of = |i: usize| level.looks.get(i);
    let first = look_of(on.first()?.0);
    if on.iter().all(|(i, _)| look_of(*i) == first) {
        return None;
    }
    let mut best: Option<(usize, f64, (DVec3, f64))> = None;
    for (from, to) in on.iter().flat_map(|(_, outline)| edges(outline)) {
        let normal = side.plane.normal.cross(to - from).normalize_or_zero();
        let distance = normal.dot(from);
        let half = |normal: DVec3, distance: f64| {
            let mut looks: Vec<Option<_>> = Vec::new();
            let mut sum = 0.0;
            for (look, outline) in on {
                let size = area(&in_front(outline, normal, distance));
                if size > LEAST_AREA {
                    sum += size;
                    if !looks.contains(&look_of(*look)) {
                        looks.push(look_of(*look));
                    }
                }
            }
            (looks.len(), sum)
        };
        let (a, b) = (half(normal, distance), half(-normal, -distance));
        if normal == DVec3::ZERO || a.0 == 0 || b.0 == 0 {
            continue;
        }
        // Few textures on both sides first, then halves of the same size.
        let (kinds, uneven) = (a.0 + b.0, (a.1 - b.1).abs());
        let better = |(k, u, _): &(usize, f64, _)| kinds < *k || (kinds == *k && uneven < u - 0.5);
        if best.as_ref().is_none_or(better) {
            best = Some((kinds, uneven, (normal, distance)));
        }
    }
    best.map(|(_, _, cut)| cut)
}
