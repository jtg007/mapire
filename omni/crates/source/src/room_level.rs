//! Maps made of rooms with a floor and a ceiling, as Doom and Duke Nukem 3D have them, and how a
//! room of any shape falls into convex pieces.

use glam::{DVec2, DVec3};
use omni_map::Plane;

use crate::old_textures::Picture;

/// Points closer than this are the same.
const SAME: f64 = 0.02;
/// Smaller pieces are left out. Larger ones would be missed: whoever stands there sees a hole.
const SMALLEST: f64 = 0.1;
/// The search starts with a square this much larger than the room.
const MARGIN: f64 = 64.0;
const DEEPEST: usize = 400;

/// A floor or a ceiling: `z = height + slope · (p - at)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Level2 {
    pub height: f64,
    pub slope: DVec2,
    pub at: DVec2,
}

impl Level2 {
    pub(crate) fn flat(height: f64) -> Self {
        Self {
            height,
            slope: DVec2::ZERO,
            at: DVec2::ZERO,
        }
    }

    pub(crate) fn z(&self, p: DVec2) -> f64 {
        self.height + self.slope.dot(p - self.at)
    }

    pub(crate) fn plane_up(&self) -> Plane {
        let normal = DVec3::new(-self.slope.x, -self.slope.y, 1.0).normalize();
        let distance = normal.dot(self.at.extend(self.height));
        Plane { normal, distance }
    }
}

/// How a picture lies on a floor: pixels for each unit along two directions, and their start.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FlatLook {
    pub texture: usize,
    pub u: (DVec2, f64),
    pub v: (DVec2, f64),
}

/// How a picture lies on a wall, seen from the room: `u` grows from the start of the wall, `v`
/// downwards from `anchor`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WallLook {
    pub texture: usize,
    pub u_start: f64,
    pub u_per_unit: f64,
    pub v_start: f64,
    pub v_per_unit: f64,
    pub anchor: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Moving {
    No,
    /// Closed; opens upwards.
    Door,
    /// Goes down when somebody touches it, and up again.
    Lift,
}

#[derive(Clone, Debug)]
pub(crate) struct Room {
    pub floor: Level2,
    pub ceiling: Level2,
    pub floor_look: Option<FlatLook>,
    /// `None` is the open sky.
    pub ceiling_look: Option<FlatLook>,
    /// From 0 to 1.
    pub light: f64,
    pub moving: Moving,
    /// Damage for each second on the floor.
    pub hurts: f64,
}

/// One side of a wall. The room lies to the right of the way from `from` to `to`.
#[derive(Clone, Debug)]
pub(crate) struct RoomWall {
    pub from: DVec2,
    pub to: DVec2,
    pub room: usize,
    /// The other side of an opening into the next room.
    pub twin: Option<usize>,
    pub upper: Option<WallLook>,
    pub middle: Option<WallLook>,
    pub lower: Option<WallLook>,
    /// Nobody gets through the grate in the opening.
    pub blocks: bool,
}

#[derive(Clone)]
pub(crate) struct OldTexture {
    pub name: String,
    pub size: [u32; 2],
    pub picture: Option<Picture>,
    pub holes: bool,
}

/// An object of the old game, already with the name of its Source class.
#[derive(Clone)]
pub(crate) struct OldObject {
    pub class: &'static str,
    pub at: DVec3,
    pub yaw: f64,
    pub name: Option<String>,
}

/// A line that carries everybody who crosses it to another place.
#[derive(Clone)]
pub(crate) struct OldTeleport {
    pub from: DVec2,
    pub to: DVec2,
    pub bottom: f64,
    pub goal: String,
}

#[derive(Clone, Default)]
pub(crate) struct RoomLevel {
    pub rooms: Vec<Room>,
    pub walls: Vec<RoomWall>,
    pub textures: Vec<OldTexture>,
    pub objects: Vec<OldObject>,
    pub teleports: Vec<OldTeleport>,
    pub notes: Vec<String>,
}

/// A convex part of a room. Its corners run against the clock.
#[derive(Clone, Debug)]
pub(crate) struct Piece {
    pub outline: Vec<DVec2>,
    /// All corners it was made of, also those on straight edges now.
    pub corners: Vec<DVec2>,
}

pub(crate) fn cross(a: DVec2, b: DVec2) -> f64 {
    a.x * b.y - a.y * b.x
}

pub(crate) fn area(outline: &[DVec2]) -> f64 {
    let next = outline.iter().cycle().skip(1);
    outline
        .iter()
        .zip(next)
        .map(|(a, b)| cross(*a, *b))
        .sum::<f64>()
        * 0.5
}

/// The part of `outline` to the right of the line, or to the left with `sign` -1.
pub(crate) fn cut(outline: &[DVec2], from: DVec2, dir: DVec2, sign: f64) -> Vec<DVec2> {
    let side = |p: DVec2| -cross(dir, p - from) * sign;
    let mut out: Vec<DVec2> = Vec::with_capacity(outline.len() + 1);
    for (i, &here) in outline.iter().enumerate() {
        let next = outline[(i + 1) % outline.len()];
        let (a, b) = (side(here), side(next));
        if a >= -SAME {
            out.push(here);
        }
        if (a > SAME && b < -SAME) || (a < -SAME && b > SAME) {
            out.push(here.lerp(next, a / (a - b)));
        }
    }
    out.dedup_by(|a, b| a.distance(*b) < SAME);
    if out.len() > 2 && out[0].distance(out[out.len() - 1]) < SAME {
        out.pop();
    }
    if out.len() < 3 || area(&out).abs() < SMALLEST {
        out.clear();
    }
    out
}

type Line = (DVec2, DVec2);

/// Cuts the room inside of `lines` into convex pieces. Lines may have gaps; what is open to the
/// outside there is left out.
pub(crate) fn convex_pieces(lines: &[Line]) -> Vec<Piece> {
    let (mut low, mut high) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for p in lines.iter().flat_map(|(a, b)| [*a, *b]) {
        low = low.min(p);
        high = high.max(p);
    }
    if !low.is_finite() || !high.is_finite() {
        return Vec::new();
    }
    let (low, high) = (low - MARGIN, high + MARGIN);
    let all = vec![
        low,
        DVec2::new(high.x, low.y),
        high,
        DVec2::new(low.x, high.y),
    ];
    let mut out = Vec::new();
    let mut work = vec![(all, lines.to_vec(), 0usize)];
    while let Some((outline, lines, depth)) = work.pop() {
        let Some(best) = best_line(&lines).filter(|_| depth < DEEPEST) else {
            continue;
        };
        let (from, to) = lines[best];
        let dir = (to - from).normalize_or_zero();
        let (mut right, mut left) = (Vec::new(), Vec::new());
        for (a, b) in lines {
            let side = |p: DVec2| -cross(dir, p - from);
            let (sa, sb) = (side(a), side(b));
            if sa.abs() <= SAME && sb.abs() <= SAME {
                // On the line itself: done if it looks the same way.
                if (b - a).dot(dir) < 0.0 {
                    left.push((a, b));
                }
            } else if sa >= -SAME && sb >= -SAME {
                right.push((a, b));
            } else if sa <= SAME && sb <= SAME {
                left.push((a, b));
            } else {
                let middle = a.lerp(b, sa / (sa - sb));
                let (first, second) = if sa > 0.0 {
                    (&mut right, &mut left)
                } else {
                    (&mut left, &mut right)
                };
                first.push((a, middle));
                second.push((middle, b));
            }
        }
        let inside = cut(&outline, from, dir, 1.0);
        let outside = cut(&outline, from, dir, -1.0);
        if !inside.is_empty() {
            if right.is_empty() {
                let edge = |p: &DVec2| {
                    (p.x - low.x).abs() < 1.0
                        || (p.y - low.y).abs() < 1.0
                        || (p.x - high.x).abs() < 1.0
                        || (p.y - high.y).abs() < 1.0
                };
                if !inside.iter().any(edge) {
                    out.push(Piece {
                        corners: inside.clone(),
                        outline: inside,
                    });
                }
            } else {
                work.push((inside, right, depth + 1));
            }
        }
        if !outside.is_empty() && !left.is_empty() {
            work.push((outside, left, depth + 1));
        }
    }
    out
}

/// The line that cuts the fewest others and has about as many on both sides.
fn best_line(lines: &[Line]) -> Option<usize> {
    let every = lines.len().div_ceil(48).max(1);
    let rate = |i: usize| {
        let (from, to) = lines[i];
        let dir = (to - from).normalize_or_zero();
        if dir == DVec2::ZERO {
            return f64::INFINITY;
        }
        let (mut cuts, mut balance) = (0.0, 0.0f64);
        for (a, b) in lines {
            let (sa, sb) = (cross(dir, *a - from), cross(dir, *b - from));
            if (sa > SAME && sb < -SAME) || (sa < -SAME && sb > SAME) {
                cuts += 1.0;
            } else {
                balance += (sa + sb).signum() * f64::from(u8::from((sa + sb).abs() > SAME));
            }
        }
        cuts * 8.0 + balance.abs()
    };
    let rated = (0..lines.len()).step_by(every).map(|i| (rate(i), i));
    let best = rated.min_by(|a, b| a.0.total_cmp(&b.0))?;
    best.0.is_finite().then_some(best.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(corners: &[(f64, f64)]) -> Vec<Line> {
        let p: Vec<DVec2> = corners.iter().map(|(x, y)| DVec2::new(*x, *y)).collect();
        (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).collect()
    }

    fn total(pieces: &[Piece]) -> f64 {
        pieces.iter().map(|p| area(&p.outline)).sum()
    }

    #[test]
    fn a_room_with_a_pillar_keeps_its_floor() {
        // The room runs with the clock, the pillar against it.
        let mut lines = ring(&[(0.0, 0.0), (0.0, 512.0), (512.0, 512.0), (512.0, 0.0)]);
        lines.extend(ring(&[
            (200.0, 200.0),
            (300.0, 200.0),
            (300.0, 300.0),
            (200.0, 300.0),
        ]));
        let pieces = convex_pieces(&lines);
        assert!((total(&pieces) - (512.0 * 512.0 - 100.0 * 100.0)).abs() < 1.0);
        assert!(pieces.len() <= 6, "{}", pieces.len());
        for piece in &pieces {
            let n = piece.outline.len();
            for i in 0..n {
                let [a, b, c] = [0, 1, 2].map(|k| piece.outline[(i + k) % n]);
                assert!(cross(b - a, c - b) > -0.01, "not convex");
            }
        }
    }

    #[test]
    fn an_open_room_does_not_fill_the_world() {
        let mut lines = ring(&[(0.0, 0.0), (0.0, 512.0), (512.0, 512.0), (512.0, 0.0)]);
        lines.remove(2);
        assert_eq!(total(&convex_pieces(&lines)), 0.0);
    }
}
