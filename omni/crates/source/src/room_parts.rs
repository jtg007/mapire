//! Doors, lifts, bars and ramps between rooms.

use glam::DVec2;
use omni_map::{Block, Entity};

use crate::room_blocks::{Look, RoomBlocks};
use crate::room_level::{Level2, Moving, RoomLevel, area};

/// A soldier walks up a step this high; higher ones up to a jump get a ramp nobody sees.
const STEP: f64 = 17.0;
const JUMP: f64 = 44.0;

impl RoomBlocks<'_> {
    fn next_to(&self, walls: &[usize]) -> impl Iterator<Item = &crate::room_level::Room> {
        let twins = walls.iter().filter_map(|&w| self.level.walls[w].twin);
        let rooms: Vec<usize> = twins.map(|t| self.level.walls[t].room).collect();
        rooms.into_iter().map(|r| &self.level.rooms[r])
    }

    pub(crate) fn low_of_lift(&self, room: usize, walls: &[usize]) -> f64 {
        let own = self.level.rooms[room].floor.height;
        self.next_to(walls)
            .map(|r| r.floor.height)
            .fold(own, f64::min)
    }

    pub(crate) fn top_of_door(&self, room: usize, walls: &[usize]) -> f64 {
        let own = self.level.rooms[room].floor.height;
        let open = self.next_to(walls).filter(|r| r.moving != Moving::Door);
        let top = open.map(|r| r.ceiling.height).fold(f64::INFINITY, f64::min);
        if top.is_finite() { top.max(own) } else { own }
    }

    pub(crate) fn add_moving(&mut self, room: usize, blocks: Vec<Block>) {
        let is_lift = self.level.rooms[room].moving == Moving::Lift;
        let (lip, angles, wait) = if is_lift {
            ("0", "90 0 0", "3")
        } else {
            ("6", "-90 0 0", "4")
        };
        let door = Entity::brush(format!("old_door_{room}"), "func_door", blocks)
            .with_property("movedir", angles)
            .with_property("speed", "180")
            .with_property("lip", lip)
            .with_property("wait", wait)
            .with_property("forceclosed", "0")
            .with_property("dmg", "0")
            // Opens for everybody who touches or uses it.
            .with_property("spawnflags", "1280")
            .with_property("noise1", "Doors.Move1")
            .with_property("noise2", "Doors.FullOpen1");
        self.entities.push(door);
    }

    /// Bars, windows and other pictures with holes in an opening.
    pub(crate) fn grate(&mut self, index: usize) {
        let level = self.level;
        let wall = &level.walls[index];
        let Some(look) = wall.middle else { return };
        let Some(twin) = wall.twin else { return };
        let other = &level.walls[twin];
        // Both sides show it; one block is enough.
        if other.middle.is_some() && twin < index {
            return;
        }
        let (a, b) = (wall.room, other.room);
        let middle = wall.from.midpoint(wall.to);
        let mut low = self.floors[a].z(middle).max(self.floors[b].z(middle));
        let mut high = self.ceilings[a].z(middle).min(self.ceilings[b].z(middle));
        let size = &level.textures[look.texture].size;
        let tall = f64::from(size[1]) / look.v_per_unit.max(1e-6);
        if level.textures[look.texture].holes {
            // It hangs there once and does not repeat.
            let top = look.anchor + look.v_start / look.v_per_unit.max(1e-6);
            high = high.min(top);
            low = low.max(top - tall);
        }
        if high - low < 4.0 {
            return;
        }
        let dir = (wall.to - wall.from).normalize_or_zero();
        let out = dir.perp();
        let outline = [
            wall.from - out,
            wall.to - out,
            wall.to + out,
            wall.from + out,
        ];
        let mut outline = outline.to_vec();
        if area(&outline) < 0.0 {
            outline.reverse();
        }
        let shown = Look::Grate(look, wall.from, wall.to);
        let is_long = |i: usize| {
            let edge = outline[(i + 1) % 4] - outline[i];
            edge.normalize_or_zero().dot(dir).abs() > 0.9 && edge.length() > 2.5
        };
        let block = self.prism(
            &outline,
            (Level2::flat(low), Look::Hidden),
            (Level2::flat(high), Look::Hidden),
            |i| if is_long(i) { shown } else { Look::Hidden },
        );
        let Some(block) = block else { return };
        let class = if wall.blocks || other.blocks {
            "func_detail"
        } else {
            "func_illusionary"
        };
        let grate = Entity::brush(format!("old_grate_{index}"), class, vec![block]);
        self.entities.push(grate);
    }

    /// Steps of old games are higher than a soldier of Empires climbs without jumping.
    pub(crate) fn ramp(&mut self, index: usize) -> bool {
        let level = self.level;
        let wall = &level.walls[index];
        let Some(twin) = wall.twin else { return false };
        let (own, other) = (
            &level.rooms[wall.room],
            &level.rooms[level.walls[twin].room],
        );
        let height = other.floor.height - own.floor.height;
        let is_even = own.floor.slope == DVec2::ZERO && other.floor.slope == DVec2::ZERO;
        let is_still = own.moving != Moving::Lift && other.moving != Moving::Lift;
        let length = wall.from.distance(wall.to);
        if !(STEP..JUMP).contains(&height) || !is_even || !is_still || length < 24.0 {
            return false;
        }
        let dir = (wall.to - wall.from) / length;
        let into = -dir.perp();
        let mut outline = vec![
            wall.from + dir,
            wall.to - dir,
            wall.to - dir + into * height,
            wall.from + dir + into * height,
        ];
        if area(&outline) < 0.0 {
            outline.reverse();
        }
        let slope = Level2 {
            height: other.floor.height,
            slope: -into,
            at: wall.from,
        };
        let bottom = Level2::flat(own.floor.height - 1.0);
        let block = self.prism(
            &outline,
            (bottom, Look::Hidden),
            (slope, Look::Hidden),
            |_| Look::Hidden,
        );
        let Some(mut block) = block else { return false };
        for face in &mut block.faces {
            face.material = "TOOLS/TOOLSPLAYERCLIP".to_owned();
        }
        self.world.push(block);
        true
    }
}

/// A word for what each texture is used for. It helps to find a stand-in for a missing one.
pub(crate) fn uses_of_textures(level: &RoomLevel) -> Vec<&'static str> {
    let mut out = vec!["concrete"; level.textures.len()];
    let bars = level.walls.iter().filter(|w| w.twin.is_some());
    for look in bars.filter_map(|w| w.middle) {
        out[look.texture] = "grate";
    }
    for wall in &level.walls {
        let word = match level.rooms[wall.room].ceiling_look {
            Some(_) => "concrete",
            None => "brick",
        };
        let middle = wall.middle.filter(|_| wall.twin.is_none());
        for look in [wall.upper, middle, wall.lower].into_iter().flatten() {
            out[look.texture] = word;
        }
    }
    for room in &level.rooms {
        let is_open = room.ceiling_look.is_none();
        if let Some(look) = room.ceiling_look {
            out[look.texture] = "plaster";
        }
        if let Some(look) = room.floor_look {
            out[look.texture] = if is_open { "ground" } else { "floorplate" };
        }
    }
    out
}
