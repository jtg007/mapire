//! Turns rooms with a floor and a ceiling into blocks: floors, ceilings, walls, doors and lifts.

use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use omni_map::{Block, Entity, Face, Plane, UvAxis};

use crate::old_textures::{OldTextures, Surface};
use crate::room_level::{
    FlatLook, Level2, Moving, Piece, RoomLevel, RoomWall, WallLook, area, convex_pieces, cross, cut,
};
use crate::room_parts::uses_of_textures;
use crate::room_pieces::join_pieces;

const NODRAW: &str = "TOOLS/TOOLSNODRAW";
const SKYBOX: &str = "TOOLS/TOOLSSKYBOX";
const THICK: f64 = 16.0;
/// Heights of the sides nobody sees.
const STEP_OUTSIDE: f64 = 8.0;
const MOST_RAMPS: usize = 500;

/// What a side of a block shows.
#[derive(Clone, Copy)]
pub(crate) enum Look {
    Hidden,
    Sky,
    Flat(FlatLook),
    Wall(WallLook, DVec2, DVec2),
    /// Bars and other pictures you look through.
    Grate(WallLook, DVec2, DVec2),
}

pub(crate) struct RoomBlocks<'a> {
    pub(crate) level: &'a RoomLevel,
    /// Each texture for closed walls and for bars. A wall with holes would leave the map open.
    materials: Vec<[(String, [f64; 2]); 2]>,
    pub textures: OldTextures,
    pub world: Vec<Block>,
    pub entities: Vec<Entity>,
    /// Middle of each piece of a room, its size and its room.
    pub spots: Vec<(DVec2, f64, usize)>,
    pub(crate) count: usize,
    /// Floors and ceilings that stay when doors are open and lifts are down.
    pub(crate) floors: Vec<Level2>,
    pub(crate) ceilings: Vec<Level2>,
    corners: BTreeMap<(i64, i64), (f64, f64)>,
    /// The closed walls that meet in a corner.
    next_walls: BTreeMap<(i64, i64), Vec<usize>>,
}

/// Where a block below `height` ends. Whole steps: the compiler of the game stumbles over blocks
/// that end a hair apart.
fn outside_below(height: f64) -> f64 {
    ((height - THICK) / STEP_OUTSIDE).floor() * STEP_OUTSIDE
}

fn outside_above(height: f64) -> f64 {
    -outside_below(-height)
}

const THINNER_AT_MOST: usize = 12;
/// Nothing measured yet.
const NO_REACH: (f64, f64) = (f64::INFINITY, f64::NEG_INFINITY);

fn corner_key(p: DVec2) -> (i64, i64) {
    let near = (p * 8.0).round();
    (near.x as i64, near.y as i64)
}

fn side_plane(a: DVec2, b: DVec2) -> Plane {
    let dir = (b - a).normalize_or_zero();
    let normal = DVec3::new(dir.y, -dir.x, 0.0);
    Plane {
        normal,
        distance: normal.dot(a.extend(0.0)),
    }
}

fn down(level: &Level2) -> Plane {
    let up = level.plane_up();
    Plane {
        normal: -up.normal,
        distance: -up.distance,
    }
}

impl<'a> RoomBlocks<'a> {
    /// `ramps` lead up high steps, one block each.
    pub(crate) fn new(level: &'a RoomLevel, map: &str, ramps: bool) -> Self {
        let mut textures = OldTextures::default();
        let mut materials = Vec::new();
        let uses = uses_of_textures(level);
        for (texture, usage) in level.textures.iter().zip(uses) {
            let picture = texture.picture.as_ref();
            let mut add = |name: &str, surface| {
                let own = picture.and_then(|p| textures.add(map, name, p, surface));
                let own = own.unwrap_or_else(|| {
                    let name = format!("{}_{usage}", texture.name);
                    textures.missing(&name, texture.size)
                });
                let growth = textures.growth(&own, texture.size);
                (own, growth)
            };
            let closed = add(&texture.name, Surface::Wall);
            let open = if texture.holes {
                add(&format!("{}_open", texture.name), Surface::Holes)
            } else {
                closed.clone()
            };
            materials.push([closed, open]);
        }
        let mut out = Self {
            level,
            materials,
            textures,
            world: Vec::new(),
            entities: Vec::new(),
            spots: Vec::new(),
            count: 0,
            floors: level.rooms.iter().map(|r| r.floor).collect(),
            ceilings: level.rooms.iter().map(|r| r.ceiling).collect(),
            corners: BTreeMap::new(),
            next_walls: BTreeMap::new(),
        };
        out.build(if ramps { MOST_RAMPS } else { 0 });
        out
    }

    fn face(&self, plane: Plane, look: Look) -> Face {
        let (texture, axes) = match look {
            Look::Hidden => return Face::new(plane, NODRAW),
            Look::Sky => return Face::new(plane, SKYBOX),
            Look::Flat(l) => {
                let axis = |(way, start): (DVec2, f64)| (way.extend(0.0), start);
                (l.texture, [axis(l.u), axis(l.v)])
            }
            Look::Wall(l, from, to) | Look::Grate(l, from, to) => {
                let dir = (to - from).normalize_or_zero();
                let u = dir * l.u_per_unit;
                let u_start = l.u_start - u.dot(from);
                let v_start = l.v_start + l.v_per_unit * l.anchor;
                let v = DVec3::new(0.0, 0.0, -l.v_per_unit);
                (l.texture, [(u.extend(0.0), u_start), (v, v_start)])
            }
        };
        let Some([closed, open]) = self.materials.get(texture) else {
            return Face::new(plane, NODRAW);
        };
        let is_open = matches!(look, Look::Grate(..));
        let (material, growth) = if is_open { open } else { closed };
        let mut face = Face::new(plane, material.clone());
        let size = self.level.textures[texture].size;
        let axis = |i: usize| {
            let (way, start) = axes[i];
            let length = way.length().max(1e-6);
            let whole = f64::from(size[i].max(1)) * growth[i];
            UvAxis {
                axis: way / length,
                offset: (start * growth[i]).rem_euclid(whole),
                scale: 1.0 / (length * growth[i]),
            }
        };
        [face.u_axis, face.v_axis] = [axis(0), axis(1)];
        face
    }

    /// A block over `outline`, which runs against the clock. `sides` belong to the edges.
    pub(crate) fn prism(
        &mut self,
        outline: &[DVec2],
        bottom: (Level2, Look),
        top: (Level2, Look),
        sides: impl Fn(usize) -> Look,
    ) -> Option<Block> {
        let least = outline.iter().map(|p| top.0.z(*p) - bottom.0.z(*p));
        if outline.len() < 3 || least.fold(0.0, f64::max) < 0.5 {
            return None;
        }
        let mut faces = vec![
            self.face(top.0.plane_up(), top.1),
            self.face(down(&bottom.0), bottom.1),
        ];
        for (i, a) in outline.iter().enumerate() {
            let b = outline[(i + 1) % outline.len()];
            faces.push(self.face(side_plane(*a, b), sides(i)));
        }
        let block = Block {
            id: format!("w_{}", self.count + 1),
            name: None,
            faces,
            visgroup_ids: Vec::new(),
            vmf_solid_id: None,
            editor_meta: None,
        };
        block.reconstruct().ok()?;
        self.count += 1;
        Some(block)
    }

    fn build(&mut self, most_ramps: usize) {
        let level = self.level;
        let mut of_room: Vec<Vec<usize>> = vec![Vec::new(); level.rooms.len()];
        for (i, wall) in level.walls.iter().enumerate() {
            of_room[wall.room].push(i);
        }
        for (room, walls) in of_room.iter().enumerate() {
            match level.rooms[room].moving {
                Moving::No => {}
                Moving::Lift => self.floors[room] = Level2::flat(self.low_of_lift(room, walls)),
                Moving::Door => self.ceilings[room] = Level2::flat(self.top_of_door(room, walls)),
            }
        }
        self.measure_corners();
        for (room, walls) in of_room.iter().enumerate() {
            let lines: Vec<_> = walls
                .iter()
                .map(|&w| (level.walls[w].from, level.walls[w].to))
                .collect();
            let mut moving = Vec::new();
            for piece in join_pieces(convex_pieces(&lines)) {
                for piece in self.split_at_openings(piece, walls) {
                    let middle = piece.outline.iter().sum::<DVec2>() / piece.outline.len() as f64;
                    self.spots.push((middle, area(&piece.outline), room));
                    self.floor_and_ceiling(room, &piece, walls, &mut moving);
                }
            }
            if !moving.is_empty() {
                self.add_moving(room, moving);
            }
        }
        let mut thick = self.thicknesses();
        self.thin_out(&mut thick);
        let mut ramps = 0;
        for i in 0..level.walls.len() {
            let wall = &level.walls[i];
            if wall.twin.is_none() {
                self.wall(i, &thick);
            } else {
                self.grate(i);
                if ramps < most_ramps {
                    ramps += usize::from(self.ramp(i));
                }
            }
        }
    }

    /// The wall that runs along the edge from `a` to `b` of a piece, the longest one if there are
    /// more.
    fn wall_at(&self, a: DVec2, b: DVec2, walls: &[usize]) -> Option<usize> {
        // The edge runs against the clock, the wall with it.
        let length = a.distance(b);
        let dir = (b - a) / length.max(1e-9);
        let shared = |&w: &usize| {
            let wall = &self.level.walls[w];
            let off = |p: DVec2| cross(dir, p - a).abs();
            if off(wall.from) > 0.1 || off(wall.to) > 0.1 {
                return None;
            }
            let (s, e) = ((wall.to - a).dot(dir), (wall.from - a).dot(dir));
            let both = e.min(length) - s.max(0.0);
            (both > 0.5).then_some((both, w))
        };
        let all = walls.iter().filter_map(shared);
        all.max_by(|x, y| x.0.total_cmp(&y.0)).map(|(_, w)| w)
    }

    /// Cuts a piece where one straight edge leads to rooms of different heights.
    fn split_at_openings(&self, piece: Piece, walls: &[usize]) -> Vec<Piece> {
        let mut work = vec![piece];
        let mut out = Vec::new();
        'pieces: while let Some(piece) = work.pop() {
            let n = piece.outline.len();
            for i in 0..n {
                let (a, b) = (piece.outline[i], piece.outline[(i + 1) % n]);
                let length = a.distance(b);
                let dir = (b - a) / length.max(1e-9);
                let Some(main) = self.wall_at(a, b, walls) else {
                    continue;
                };
                for &w in walls {
                    let wall = &self.level.walls[w];
                    let off = |p: DVec2| cross(dir, p - a).abs();
                    if w == main
                        || off(wall.from) > 0.1
                        || off(wall.to) > 0.1
                        || (wall.to - wall.from).dot(dir) > 0.0
                        || !self.differ(main, w)
                    {
                        continue;
                    }
                    for end in [wall.from, wall.to] {
                        let at = (end - a).dot(dir);
                        if at > 1.0 && at < length - 1.0 {
                            let across = dir.perp();
                            let halves = [1.0, -1.0].map(|s| cut(&piece.outline, end, across, s));
                            if halves.iter().all(|h| !h.is_empty()) {
                                work.extend(halves.map(|outline| Piece {
                                    outline,
                                    corners: piece.corners.clone(),
                                }));
                                continue 'pieces;
                            }
                        }
                    }
                }
            }
            out.push(piece);
        }
        out
    }

    /// Whether two walls of a room show something else above or below their opening.
    fn differ(&self, a: usize, b: usize) -> bool {
        let seen = |w: usize| {
            let twin = self.level.walls[w].twin.map(|t| &self.level.walls[t]);
            twin.map(|t| {
                let room = &self.level.rooms[t.room];
                let look = |l: Option<WallLook>| l.map(|l| l.texture);
                (
                    room.floor.height.round() as i64,
                    room.ceiling.height.round() as i64,
                    look(t.lower),
                    look(t.upper),
                )
            })
        };
        let (a, b) = (seen(a), seen(b));
        a != b && (a.is_some() || b.is_some())
    }

    fn floor_and_ceiling(
        &mut self,
        room: usize,
        piece: &Piece,
        walls: &[usize],
        moving: &mut Vec<Block>,
    ) {
        let level = self.level;
        let own = &level.rooms[room];
        let outline = &piece.outline;
        let n = outline.len();
        let edges: Vec<Option<&RoomWall>> = (0..n)
            .map(|i| {
                let wall = self.wall_at(outline[i], outline[(i + 1) % n], walls)?;
                level.walls[wall].twin.map(|t| &level.walls[t])
            })
            .collect();
        let lowest = |of: &dyn Fn(&RoomWall, DVec2) -> f64, start: f64, down: bool| {
            let mut best = start;
            for (i, twin) in edges.iter().enumerate() {
                if let Some(twin) = twin {
                    for p in [outline[i], outline[(i + 1) % n]] {
                        let z = of(twin, p);
                        best = if down { best.min(z) } else { best.max(z) };
                    }
                }
            }
            best
        };
        let (floor_level, ceiling_level) = (self.floors[room], self.ceilings[room]);
        let own_floor = outline.iter().map(|p| floor_level.z(*p));
        let own_floor = own_floor.fold(f64::INFINITY, f64::min);
        let bottom = lowest(&|t, p| self.floors[t.room].z(p), own_floor, true);
        let own_top = outline.iter().map(|p| ceiling_level.z(*p));
        let own_top = own_top.fold(f64::NEG_INFINITY, f64::max);
        let top = lowest(&|t, p| self.ceilings[t.room].z(p), own_top, false);

        let floor = own.floor_look.map_or(Look::Hidden, Look::Flat);
        let lower = |i: usize| match edges[i] {
            Some(twin) => shown(twin, twin.lower.or(twin.middle).or(twin.upper)),
            None => Look::Hidden,
        };
        let upper = |i: usize| match edges[i] {
            Some(twin) if own.ceiling_look.is_none() => {
                let open = level.rooms[twin.room].ceiling_look.is_none();
                if open {
                    Look::Sky
                } else {
                    shown(twin, twin.upper)
                }
            }
            Some(twin) => shown(twin, twin.upper.or(twin.middle).or(twin.lower)),
            None => Look::Hidden,
        };
        let (low, high) = self.reach(&piece.corners);
        let deep = Level2::flat(outside_below(bottom.min(low)));
        let high = Level2::flat(outside_above(top.max(high)));
        let block = self.prism(outline, (deep, Look::Hidden), (floor_level, floor), lower);
        self.world.extend(block);
        let ceiling = own.ceiling_look.map_or(Look::Sky, Look::Flat);
        let block = self.prism(
            outline,
            (ceiling_level, ceiling),
            (high, Look::Hidden),
            upper,
        );
        self.world.extend(block);
        match own.moving {
            Moving::No => {}
            Moving::Lift => moving.extend(self.prism(
                outline,
                (floor_level, Look::Hidden),
                (own.floor, floor),
                lower,
            )),
            Moving::Door => moving.extend(self.prism(
                outline,
                (own.floor, ceiling),
                (ceiling_level, Look::Hidden),
                upper,
            )),
        }
    }

    /// How thick each closed wall can be without reaching into the room behind it.
    fn thicknesses(&self) -> Vec<f64> {
        let walls = &self.level.walls;
        let span = |w: &RoomWall| {
            (
                self.floors[w.room].height - THICK,
                self.ceilings[w.room].height + THICK,
            )
        };
        let gap = |i: usize| {
            let wall = &walls[i];
            if wall.twin.is_some() {
                return THICK;
            }
            let dir = (wall.to - wall.from).normalize_or_zero();
            let (out, (low, high)) = (dir.perp(), span(wall));
            let mut gap = THICK * 2.0;
            for share in [0.05, 0.5, 0.95] {
                let from = wall.from.lerp(wall.to, share);
                for (k, other) in walls.iter().enumerate() {
                    let (l, h) = span(other);
                    if k == i || h < low || l > high {
                        continue;
                    }
                    let side = other.to - other.from;
                    let turn = cross(out, side);
                    if turn.abs() < 1e-6 {
                        continue;
                    }
                    let offset = other.from - from;
                    let (t, s) = (cross(offset, side) / turn, cross(offset, out) / turn);
                    if t > 0.01 && t < gap && (0.0..=1.0).contains(&s) {
                        gap = t;
                    }
                }
            }
            (gap * 0.5).clamp(1.0, THICK)
        };
        (0..walls.len()).map(gap).collect()
    }

    /// The lowest floor and the highest ceiling of all rooms that touch a corner.
    fn measure_corners(&mut self) {
        for wall in &self.level.walls {
            let (floor, ceiling) = (self.floors[wall.room], self.ceilings[wall.room]);
            for p in [wall.from, wall.to] {
                let (low, high) = self.corners.entry(corner_key(p)).or_insert(NO_REACH);
                *low = low.min(floor.z(p));
                *high = high.max(ceiling.z(p));
            }
        }
        let closed = self.level.walls.iter().enumerate();
        for (i, wall) in closed.filter(|(_, w)| w.twin.is_none()) {
            for p in [wall.from, wall.to] {
                self.next_walls.entry(corner_key(p)).or_default().push(i);
            }
        }
    }

    /// Where blocks between these corners have to end. A block that ends sooner than those next
    /// to it would leave a hole in the corner.
    fn reach(&self, points: &[DVec2]) -> (f64, f64) {
        let known = points
            .iter()
            .filter_map(|p| self.corners.get(&corner_key(*p)));
        known.fold(NO_REACH, |(low, high), (l, h)| (low.min(*l), high.max(*h)))
    }

    /// Makes short walls thinner until their outer sides do not cross in the corners.
    fn thin_out(&self, thick: &mut [f64]) {
        for _ in 0..THINNER_AT_MOST {
            let crossed = |&i: &usize| {
                let wall = &self.level.walls[i];
                let way = wall.to - wall.from;
                let [a, b] = self.outer_ends(i, thick);
                let outer = (way + b - a).dot(way.normalize_or_zero());
                wall.twin.is_none() && outer < way.length() * 0.3
            };
            let short: Vec<usize> = (0..thick.len()).filter(crossed).collect();
            if short.is_empty() {
                break;
            }
            for i in short {
                thick[i] *= 0.6;
            }
        }
    }

    /// From both ends of a wall to its outer side, so that it meets the next walls there.
    fn outer_ends(&self, index: usize, thick: &[f64]) -> [DVec2; 2] {
        let walls = &self.level.walls;
        let wall = &walls[index];
        let out = (wall.to - wall.from).normalize_or_zero().perp();
        let corner = |at: DVec2, starts: bool| {
            let next = self.next_walls.get(&corner_key(at)).into_iter().flatten();
            let next = next.copied().find(|&k| {
                let end = if starts { walls[k].to } else { walls[k].from };
                k != index && end.distance(at) < 0.05
            });
            let own = thick[index];
            let Some(k) = next else {
                return out * own;
            };
            let turned = (walls[k].to - walls[k].from).normalize_or_zero().perp();
            let share = 1.0 + turned.dot(out);
            if share < 0.35 {
                return out * own;
            }
            (out + turned) / share * own.min(thick[k])
        };
        [corner(wall.from, true), corner(wall.to, false)]
    }

    fn wall(&mut self, index: usize, thick: &[f64]) {
        let level = self.level;
        let wall = &level.walls[index];
        let dir = (wall.to - wall.from).normalize_or_zero();
        if dir == DVec2::ZERO {
            return;
        }
        let [a, b] = self.outer_ends(index, thick);
        // The room is on the right, so this runs against the clock.
        let mut outline = vec![wall.from, wall.to, wall.to + b, wall.from + a];
        if area(&outline) < 0.0 {
            outline.reverse();
        }
        let (low, high) = self.reach(&[wall.from, wall.to]);
        let (low, high) = (outside_below(low), outside_above(high));
        let look = shown(wall, wall.middle.or(wall.lower).or(wall.upper));
        let is_inner = |i: usize| {
            let next = outline[(i + 1) % outline.len()];
            let on = |p: DVec2| cross(dir, p - wall.from).abs() < 0.01;
            on(outline[i]) && on(next)
        };
        let block = self.prism(
            &outline,
            (Level2::flat(low), Look::Hidden),
            (Level2::flat(high), Look::Hidden),
            |i| if is_inner(i) { look } else { Look::Hidden },
        );
        self.world.extend(block);
    }
}

fn shown(wall: &RoomWall, look: Option<WallLook>) -> Look {
    look.map_or(Look::Hidden, |l| Look::Wall(l, wall.from, wall.to))
}

/// A straight block over `outline` with the same material everywhere.
pub(crate) fn plain_prism(outline: &[DVec2], low: f64, high: f64, material: &str) -> Option<Block> {
    let mut planes = vec![Level2::flat(high).plane_up(), down(&Level2::flat(low))];
    let next = outline.iter().cycle().skip(1);
    planes.extend(outline.iter().zip(next).map(|(a, b)| side_plane(*a, *b)));
    let faces = planes.into_iter().map(|p| Face::new(p, material));
    let block = Block {
        id: String::new(),
        name: None,
        faces: faces.collect(),
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    };
    block.reconstruct().ok()?;
    Some(block)
}
