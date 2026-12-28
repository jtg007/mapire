//! Maps of Doom and Doom II as rooms.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};

use crate::doom_wad::{DoomPictures, Lump, i16_at, map_parts, map_starts, name_at, u16_at};
use crate::room_level::{
    FlatLook, Level2, Moving, OldObject, OldTeleport, OldTexture, Room, RoomLevel, RoomWall,
    WallLook,
};

/// A marine is 56 units tall, a soldier of Empires 72.
const SCALE: f64 = 1.3;
const NO_SIDE: u16 = 0xffff;
const SKY: &str = "F_SKY1";
const BLOCKS: u16 = 1;
const TWO_SIDED: u16 = 4;
const UPPER_UNPEGGED: u16 = 8;
const LOWER_UNPEGGED: u16 = 16;

/// Kinds of lines that let a floor go down and up again.
const LIFTS: &[u16] = &[10, 21, 62, 87, 88, 89, 53, 54, 95, 120, 121, 122, 123];
/// Kinds of lines that let a floor go down for good.
const FLOORS_DOWN: &[u16] = &[
    19, 23, 36, 37, 38, 45, 60, 70, 71, 82, 83, 84, 98, 102, 219, 220, 221, 222,
];
const TELEPORTS: &[u16] = &[39, 97, 125, 126, 174, 195, 207, 208, 209, 210];

struct Side {
    offset: [f64; 2],
    upper: String,
    lower: String,
    middle: String,
    sector: usize,
}

struct Sector {
    floor: f64,
    ceiling: f64,
    floor_name: String,
    ceiling_name: String,
    light: f64,
    special: u16,
    tag: u16,
}

struct Line {
    from: usize,
    to: usize,
    flags: u16,
    special: u16,
    tag: u16,
    sides: [u16; 2],
}

pub(crate) fn read(lumps: &[Lump<'_>], start: usize) -> Result<RoomLevel, String> {
    let parts = map_parts(lumps, start);
    if parts.contains_key("TEXTMAP") {
        return Err("the map is in the newer text format, which cannot be read yet".into());
    }
    let part = |name: &str| parts.get(name).copied().unwrap_or_default();
    let is_hexen = parts.contains_key("BEHAVIOR");
    let at = |bytes: &[u8], i: usize| i16_at(bytes, i).map_or(0.0, |v| f64::from(v) * SCALE);
    let points = part("VERTEXES").chunks_exact(4);
    let points: Vec<DVec2> = points.map(|c| DVec2::new(at(c, 0), at(c, 2))).collect();
    let word = |c: &[u8], i: usize| u16_at(c, i).unwrap_or(0);
    let sectors: Vec<Sector> = part("SECTORS")
        .chunks_exact(26)
        .map(|c| Sector {
            floor: at(c, 0),
            ceiling: at(c, 2),
            floor_name: name_at(c, 4),
            ceiling_name: name_at(c, 12),
            light: f64::from(word(c, 20).min(255)) / 255.0,
            special: word(c, 22),
            tag: word(c, 24),
        })
        .collect();
    let sides: Vec<Side> = part("SIDEDEFS")
        .chunks_exact(30)
        .map(|c| Side {
            offset: [0, 2].map(|i| i16_at(c, i).map_or(0.0, f64::from)),
            upper: name_at(c, 4),
            lower: name_at(c, 12),
            middle: name_at(c, 20),
            sector: usize::from(word(c, 28)),
        })
        .collect();
    let size = if is_hexen { 16 } else { 14 };
    let lines: Vec<Line> = part("LINEDEFS")
        .chunks_exact(size)
        .map(|c| Line {
            from: word(c, 0).into(),
            to: word(c, 2).into(),
            flags: word(c, 4),
            special: if is_hexen { 0 } else { word(c, 6) },
            tag: if is_hexen { 0 } else { word(c, 8) },
            sides: [word(c, size - 4), word(c, size - 2)],
        })
        .collect();
    if sectors.is_empty() || lines.is_empty() || points.is_empty() {
        return Err("the map has no rooms".into());
    }
    let things = part("THINGS");
    Ok(Reader {
        pictures: DoomPictures::new(lumps),
        known: BTreeMap::new(),
        out: RoomLevel::default(),
        points,
        sectors,
        sides,
        lines,
    }
    .run(things, is_hexen))
}

struct Reader<'a> {
    pictures: DoomPictures<'a>,
    known: BTreeMap<(String, bool), usize>,
    out: RoomLevel,
    points: Vec<DVec2>,
    sectors: Vec<Sector>,
    sides: Vec<Side>,
    lines: Vec<Line>,
}

impl Reader<'_> {
    fn texture(&mut self, name: &str, is_flat: bool) -> Option<usize> {
        if name.is_empty() || name == "-" {
            return None;
        }
        if let Some(&known) = self.known.get(&(name.to_owned(), is_flat)) {
            return Some(known);
        }
        let picture = if is_flat {
            self.pictures.flat(name)
        } else {
            self.pictures.wall(name)
        };
        let size = picture.as_ref().map(|p| p.size);
        let size = size
            .or_else(|| self.pictures.wall_size(name))
            .unwrap_or([64, 64]);
        let holes = picture.as_ref().is_some_and(|p| {
            let clear = p
                .rgba
                .iter()
                .skip(3)
                .step_by(4)
                .filter(|a| **a == 0)
                .count();
            clear * 50 > p.rgba.len() / 4
        });
        self.out.textures.push(OldTexture {
            name: if is_flat {
                format!("{name}_f")
            } else {
                name.to_owned()
            },
            size,
            picture,
            holes,
        });
        let index = self.out.textures.len() - 1;
        self.known.insert((name.to_owned(), is_flat), index);
        Some(index)
    }

    fn flat(&mut self, name: &str) -> Option<FlatLook> {
        let texture = self.texture(name, true)?;
        let step = 1.0 / SCALE;
        Some(FlatLook {
            texture,
            u: (DVec2::X * step, 0.0),
            v: (-DVec2::Y * step, 0.0),
        })
    }

    fn wall(&mut self, name: &str, offset: [f64; 2], anchor: f64) -> Option<WallLook> {
        let texture = self.texture(name, false)?;
        Some(WallLook {
            texture,
            u_start: offset[0],
            u_per_unit: 1.0 / SCALE,
            v_start: offset[1],
            v_per_unit: 1.0 / SCALE,
            anchor,
        })
    }

    fn run(mut self, things: &[u8], is_hexen: bool) -> RoomLevel {
        let tagged = |kinds: &[u16]| -> BTreeSet<u16> {
            let fitting = self.lines.iter().filter(|l| kinds.contains(&l.special));
            fitting.map(|l| l.tag).filter(|t| *t != 0).collect()
        };
        let (lifts, down) = (tagged(LIFTS), tagged(FLOORS_DOWN));
        let lowest = self.lowest_next_to();
        for (i, lowest) in lowest.into_iter().enumerate() {
            let s = &self.sectors[i];
            let (floor_name, ceiling_name) = (s.floor_name.clone(), s.ceiling_name.clone());
            let (mut floor, ceiling) = (s.floor, s.ceiling);
            let mut moving = Moving::No;
            if ceiling <= floor {
                moving = Moving::Door;
            } else if lifts.contains(&s.tag) && lowest < floor - 20.0 {
                moving = Moving::Lift;
            } else if down.contains(&s.tag) && lowest < floor {
                floor = lowest;
                self.sectors[i].floor = floor;
            }
            let s = &self.sectors[i];
            let hurts = match s.special & 0x1f {
                4 | 16 => 20.0,
                5 => 10.0,
                7 => 5.0,
                _ => 0.0,
            };
            let room = Room {
                floor: Level2::flat(floor),
                ceiling: Level2::flat(ceiling.max(floor)),
                floor_look: None,
                ceiling_look: None,
                light: s.light,
                moving,
                hurts,
            };
            let floor_look = self.flat(&floor_name);
            let ceiling_look = if ceiling_name == SKY {
                None
            } else {
                self.flat(&ceiling_name)
            };
            self.out.rooms.push(Room {
                floor_look,
                ceiling_look,
                ..room
            });
        }
        for i in 0..self.lines.len() {
            self.line(i);
        }
        self.things(things, is_hexen);
        self.out
    }

    /// The lowest floor of all rooms next to each room, or its own.
    fn lowest_next_to(&self) -> Vec<f64> {
        let mut out: Vec<f64> = self.sectors.iter().map(|s| s.floor).collect();
        for line in &self.lines {
            let sector = |i: usize| Some(self.sides.get(usize::from(line.sides[i]))?.sector);
            if let (Some(a), Some(b)) = (sector(0), sector(1))
                && a.max(b) < out.len()
            {
                out[a] = out[a].min(self.sectors[b].floor);
                out[b] = out[b].min(self.sectors[a].floor);
            }
        }
        out
    }

    fn line(&mut self, index: usize) {
        let line = &self.lines[index];
        let (flags, special, tag) = (line.flags, line.special, line.tag);
        let ends = [line.from, line.to].map(|i| self.points.get(i).copied());
        let [Some(from), Some(to)] = ends else { return };
        let of = |i: usize| -> Option<(usize, usize)> {
            let number = line.sides[i];
            let side = self
                .sides
                .get(usize::from(number))
                .filter(|_| number != NO_SIDE)?;
            (side.sector < self.sectors.len()).then_some((usize::from(number), side.sector))
        };
        let both = [of(0), of(1).filter(|_| flags & TWO_SIDED != 0)];
        if from == to || both[0].map(|b| b.1) == both[1].map(|b| b.1) && self.is_plain(both) {
            return;
        }
        let first = self.out.walls.len();
        let is_open = both.iter().all(Option::is_some);
        for (k, side) in both.into_iter().enumerate() {
            let Some((side, room)) = side else { continue };
            let (from, to) = if k == 0 { (from, to) } else { (to, from) };
            let other = both[1 - k].filter(|_| is_open).map(|b| b.1);
            let looks = self.looks(side, room, other, flags);
            self.out.walls.push(RoomWall {
                from,
                to,
                room,
                twin: other.map(|_| first + 1 - k),
                upper: looks[0].filter(|_| other.is_some()),
                middle: looks[1],
                lower: looks[2].filter(|_| other.is_some()),
                blocks: flags & BLOCKS != 0,
            });
        }
        if TELEPORTS.contains(&special) && tag != 0 {
            let bottom = both[0].map_or(0.0, |b| self.sectors[b.1].floor);
            self.out.teleports.push(OldTeleport {
                from,
                to,
                bottom,
                goal: format!("old_goal_{tag}"),
            });
        }
    }

    /// A line in the middle of one room without a picture is only there to trigger something.
    fn is_plain(&self, sides: [Option<(usize, usize)>; 2]) -> bool {
        let bare = |s: Option<(usize, usize)>| {
            s.is_none_or(|(side, _)| matches!(self.sides[side].middle.as_str(), "" | "-"))
        };
        sides[1].is_some() && sides.into_iter().all(bare)
    }

    /// Upper, middle and lower picture of a side.
    fn looks(
        &mut self,
        side: usize,
        room: usize,
        other: Option<usize>,
        flags: u16,
    ) -> [Option<WallLook>; 3] {
        let s = &self.sides[side];
        let (offset, names) = (s.offset, [&s.upper, &s.middle, &s.lower].map(String::clone));
        let own = (self.sectors[room].floor, self.sectors[room].ceiling);
        let next = other.map_or(own, |o| (self.sectors[o].floor, self.sectors[o].ceiling));
        let tall = |name: &str| {
            let size = self.pictures.wall_size(name).unwrap_or([64, 128]);
            f64::from(size[1]) * SCALE
        };
        let upper = if flags & UPPER_UNPEGGED != 0 {
            own.1
        } else {
            next.1 + tall(&names[0])
        };
        let hangs_low = flags & LOWER_UNPEGGED != 0;
        let middle = match (other, hangs_low) {
            (None, false) => own.1,
            (None, true) => own.0 + tall(&names[1]),
            (Some(_), false) => own.1.min(next.1),
            (Some(_), true) => own.0.max(next.0) + tall(&names[1]),
        };
        let lower = if hangs_low { own.1 } else { next.0 };
        [
            self.wall(&names[0], offset, upper),
            self.wall(&names[1], offset, middle),
            self.wall(&names[2], offset, lower),
        ]
    }

    fn things(&mut self, things: &[u8], is_hexen: bool) {
        let size = if is_hexen { 20 } else { 10 };
        for thing in things.chunks_exact(size) {
            let get = |i: usize| i16_at(thing, i).unwrap_or(0);
            let (x, y, yaw, kind) = if is_hexen {
                (get(2), get(4), get(8), get(10))
            } else {
                (get(0), get(2), get(4), get(6))
            };
            let class = match kind {
                1..=4 | 4001..=4004 => "info_player_start",
                11 => "info_player_deathmatch",
                14 => "info_teleport_destination",
                // Lamps, candles and torches.
                34 | 35 | 44..=46 | 55..=57 | 70 | 85 | 86 | 2028 => "light",
                _ => continue,
            };
            let at = DVec2::new(x.into(), y.into()) * SCALE;
            let room = self.room_at(at);
            let floor = room.map_or(0.0, |r| self.sectors[r].floor);
            let lift = if class == "light" { 72.0 } else { 4.0 };
            let name = (class == "info_teleport_destination")
                .then(|| room.map(|r| format!("old_goal_{}", self.sectors[r].tag)));
            self.out.objects.push(OldObject {
                class,
                at: DVec3::new(at.x, at.y, floor + lift),
                yaw: yaw.into(),
                name: name.flatten(),
            });
        }
    }

    /// The room below a point: that of the nearest line to its right.
    fn room_at(&self, at: DVec2) -> Option<usize> {
        let mut best: Option<(f64, usize)> = None;
        for wall in &self.out.walls {
            let (a, b) = (wall.from, wall.to);
            if (a.y > at.y) == (b.y > at.y) {
                continue;
            }
            let x = a.x + (at.y - a.y) / (b.y - a.y) * (b.x - a.x);
            // The room lies to the right of the wall, so on the left of it as seen from here if
            // the wall runs down.
            if x > at.x && b.y < a.y && best.is_none_or(|(far, _)| x < far) {
                best = Some((x, wall.room));
            }
        }
        best.map(|(_, room)| room)
    }
}

/// Names of all maps in the file.
pub(crate) fn map_names(lumps: &[Lump<'_>]) -> Vec<String> {
    let starts = map_starts(lumps);
    starts.into_iter().map(|i| lumps[i].name.clone()).collect()
}
