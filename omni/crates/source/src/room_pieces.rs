//! Joins pieces of a room and rooms that look the same, so that fewer blocks are needed.

use std::collections::BTreeMap;

use glam::DVec2;

use crate::room_level::{Moving, Piece, Room, RoomLevel, cross};

type Corner = (i64, i64);

fn key(p: DVec2) -> Corner {
    let near = (p * 16.0).round();
    (near.x as i64, near.y as i64)
}

/// The outline without points on straight edges, or nothing if it is not convex.
fn straightened(outline: &[DVec2]) -> Option<Vec<DVec2>> {
    let n = outline.len();
    let mut out = Vec::new();
    for i in 0..n {
        let [a, b, c] = [n - 1, 0, 1].map(|k| outline[(i + k) % n]);
        let turn = cross((b - a).normalize_or_zero(), (c - b).normalize_or_zero());
        // Nearly straight corners stay apart; making them straight would open hairline gaps.
        if turn < -1e-7 || (1e-7..1e-3).contains(&turn) {
            return None;
        }
        if turn >= 1e-3 {
            out.push(b);
        }
    }
    (out.len() >= 3).then_some(out)
}

/// Joins two pieces along the edge that starts at `i` in one and at `k` in the other.
fn joined(a: &Piece, i: usize, b: &Piece, k: usize) -> Option<Piece> {
    let (n, m) = (a.outline.len(), b.outline.len());
    let first = (1..=n).map(|s| a.outline[(i + s) % n]);
    let second = (2..m).map(|s| b.outline[(k + s) % m]);
    let outline = straightened(&first.chain(second).collect::<Vec<_>>())?;
    let corners = a.corners.iter().chain(&b.corners).copied().collect();
    Some(Piece { outline, corners })
}

/// Joins neighbors as long as the result stays convex.
pub(crate) fn join_pieces(pieces: Vec<Piece>) -> Vec<Piece> {
    let mut all: Vec<Option<Piece>> = pieces.into_iter().map(Some).collect();
    let mut edges: BTreeMap<(Corner, Corner), (usize, usize)> = BTreeMap::new();
    let mut work: Vec<usize> = (0..all.len()).rev().collect();
    while let Some(current) = work.pop() {
        let Some(piece) = all[current].clone() else {
            continue;
        };
        let n = piece.outline.len();
        let mut found = None;
        for i in 0..n {
            let ends = (key(piece.outline[i]), key(piece.outline[(i + 1) % n]));
            let Some(&(other, k)) = edges.get(&(ends.1, ends.0)) else {
                continue;
            };
            let near = all[other].as_ref().filter(|p| {
                let m = p.outline.len();
                other != current
                    && k < m
                    && (key(p.outline[k]), key(p.outline[(k + 1) % m])) == (ends.1, ends.0)
            });
            if let Some(both) = near.and_then(|p| joined(&piece, i, p, k)) {
                found = Some((other, both));
                break;
            }
        }
        if let Some((other, both)) = found {
            all[other] = None;
            all[current] = Some(both);
            work.push(current);
            continue;
        }
        for i in 0..n {
            let ends = (key(piece.outline[i]), key(piece.outline[(i + 1) % n]));
            edges.insert(ends, (current, i));
        }
    }
    all.into_iter().flatten().collect()
}

/// Makes one room of neighbors that differ only in their light, for maps with too many blocks.
pub(crate) fn join_rooms(level: &RoomLevel) -> RoomLevel {
    let mut level = level.clone();
    let same = |a: &Room, b: &Room| {
        let still = |r: &Room| r.moving == Moving::No && r.floor.slope == DVec2::ZERO;
        still(a)
            && still(b)
            && a.ceiling.slope == DVec2::ZERO
            && b.ceiling.slope == DVec2::ZERO
            && a.floor.height == b.floor.height
            && a.ceiling.height == b.ceiling.height
            && a.hurts == b.hurts
            && a.floor_look.map(|l| l.texture) == b.floor_look.map(|l| l.texture)
            && a.ceiling_look.map(|l| l.texture) == b.ceiling_look.map(|l| l.texture)
    };
    let mut joined_to: Vec<usize> = (0..level.rooms.len()).collect();
    let mut gone = vec![false; level.walls.len()];
    for (i, wall) in level.walls.iter().enumerate() {
        let Some(twin) = wall.twin else { continue };
        let other = &level.walls[twin];
        let is_open = wall.middle.is_none() && other.middle.is_none();
        if is_open && same(&level.rooms[wall.room], &level.rooms[other.room]) {
            gone[i] = true;
            let (a, b) = (root(&joined_to, wall.room), root(&joined_to, other.room));
            joined_to[a.max(b)] = a.min(b);
        }
    }
    let mut place = vec![None; gone.len()];
    let mut kept = 0;
    for (i, gone) in gone.iter().enumerate() {
        if !gone {
            place[i] = Some(kept);
            kept += 1;
        }
    }
    let walls = std::mem::take(&mut level.walls).into_iter().zip(&gone);
    let walls = walls.filter(|(_, gone)| !**gone).map(|(mut wall, _)| {
        wall.room = root(&joined_to, wall.room);
        wall.twin = wall.twin.and_then(|t| place[t]);
        wall
    });
    level.walls = walls.collect();
    level
}

fn root(joined_to: &[usize], mut room: usize) -> usize {
    while joined_to[room] != room {
        room = joined_to[room];
    }
    room
}

#[cfg(test)]
mod tests {
    use glam::DVec2;

    use super::join_pieces;
    use crate::room_level::{Piece, area};

    #[test]
    fn a_row_of_squares_becomes_one_piece_and_an_l_stays_two() {
        let square = |x: f64, y: f64| {
            let outline: Vec<DVec2> = [(0.0, 0.0), (64.0, 0.0), (64.0, 64.0), (0.0, 64.0)]
                .map(|(a, b)| DVec2::new(x + a, y + b))
                .to_vec();
            let corners = outline.clone();
            Piece { outline, corners }
        };
        let row = join_pieces((0..5).map(|i| square(64.0 * f64::from(i), 0.0)).collect());
        assert_eq!(row.len(), 1);
        assert_eq!(row[0].outline.len(), 4);
        assert!((area(&row[0].outline) - 5.0 * 4096.0).abs() < 1e-6);
        assert!(row[0].corners.contains(&DVec2::new(128.0, 0.0)));
        let bent = vec![square(0.0, 0.0), square(64.0, 0.0), square(0.0, 64.0)];
        assert_eq!(join_pieces(bent).len(), 2);
    }
}
