//! Maps of Duke Nukem 3D and other games on the Build engine as rooms.

use std::collections::BTreeMap;

use glam::DVec2;

use crate::doom_wad::{i16_at, i32_at, u16_at};
use crate::old_textures::Picture;
use crate::room_level::{
    FlatLook, Level2, Moving, OldObject, OldTexture, Room, RoomLevel, RoomWall, WallLook,
};

/// Duke's eyes are 608 units above the floor, those of a soldier of Empires 64.
const SCALE: f64 = 0.1;
/// Heights count sixteen times finer, and downwards.
const SCALE_Z: f64 = -SCALE / 16.0;
/// Units of the old game that one pixel covers at the usual size.
const PIXEL: f64 = 16.0 * SCALE;
const VERSION: i32 = 7;
const MOST: usize = 65_535;
const START_SPRITE: i16 = 1405;

const OPEN_SKY: i16 = 1;
const SLOPED: i16 = 2;
const TURNED: i16 = 4;
const FINER: i16 = 8;
const WALL_BLOCKS: i16 = 1;
const WALL_SWAPPED: i16 = 2;
const WALL_FROM_BELOW: i16 = 4;
const WALL_MIRRORED: i16 = 8;
const WALL_GRATE: i16 = 16;
const WALL_ONE_WAY: i16 = 32;
/// Doors that swing or slide sideways; what stands in their middle is the door itself.
const SIDEWAYS_DOORS: &[i16] = &[23, 25];

/// Pictures by number, and the colors of the game.
#[derive(Default)]
pub(crate) struct DukePictures {
    pub palette: Vec<u8>,
    tiles: BTreeMap<i16, ([u32; 2], Vec<u8>)>,
}

impl DukePictures {
    /// Takes over what a file such as `TILES000.ART` or `PALETTE.DAT` has in it.
    pub(crate) fn add(&mut self, name: &str, bytes: &[u8]) {
        let name = name.to_ascii_lowercase();
        if name == "palette.dat" && bytes.len() >= 768 {
            // Old screens knew 64 steps for each color.
            self.palette = bytes[..768].iter().map(|v| v.saturating_mul(4)).collect();
        } else if name.ends_with(".art") {
            self.add_tiles(bytes);
        }
    }

    fn add_tiles(&mut self, bytes: &[u8]) -> Option<()> {
        let (first, last) = (i32_at(bytes, 8)?, i32_at(bytes, 12)?);
        let count = usize::try_from(last.checked_sub(first)?.checked_add(1)?).ok()?;
        if count > MOST || i32_at(bytes, 0)? != 1 {
            return None;
        }
        let mut at = 16 + count * 8;
        for i in 0..count {
            let side = |start: usize| Some(u32::from(u16_at(bytes, start + i * 2)?));
            let size = [side(16)?, side(16 + count * 2)?];
            let length = (size[0] * size[1]) as usize;
            if length > 0 {
                let pixels = bytes.get(at..at + length)?;
                let number = i16::try_from(first + i as i32).ok()?;
                self.tiles.insert(number, (size, pixels.to_vec()));
            }
            at += length;
        }
        Some(())
    }

    fn picture(&self, number: i16) -> Option<(Picture, bool)> {
        let (size, pixels) = self.tiles.get(&number)?;
        let [w, h] = size.map(|s| s as usize);
        let mut rgba = vec![0u8; w * h * 4];
        let mut clear = 0;
        for x in 0..w {
            for y in 0..h {
                let color = pixels[x * h + y];
                if color == 255 {
                    clear += 1;
                    continue;
                }
                let at = usize::from(color) * 3;
                let shown = match self.palette.get(at..at + 3) {
                    Some(c) => [c[0], c[1], c[2], 255],
                    None => [color, color, color, 255],
                };
                rgba[(y * w + x) * 4..][..4].copy_from_slice(&shown);
            }
        }
        let holes = clear * 50 > w * h;
        Some((Picture { size: *size, rgba }, holes))
    }
}

struct Sector {
    first: usize,
    count: usize,
    /// Height, kind, picture and slope of the ceiling and the floor.
    levels: [(f64, i16, i16, i16); 2],
    pans: [[u8; 2]; 2],
    shade: i8,
    kind: i16,
}

struct Wall {
    at: DVec2,
    next: usize,
    twin: i16,
    behind: i16,
    kind: i16,
    picture: i16,
    grate: i16,
    repeat: [u8; 2],
    pan: [u8; 2],
}

pub(crate) fn is_duke_map(bytes: &[u8]) -> bool {
    let sectors = u16_at(bytes, 20).map_or(0, usize::from);
    let walls = u16_at(bytes, 22 + sectors * 40).map_or(0, usize::from);
    i32_at(bytes, 0) == Some(VERSION) && sectors > 0 && walls >= 3 && {
        bytes.len() >= 24 + sectors * 40 + walls * 32
    }
}

struct Reader<'a> {
    pictures: &'a DukePictures,
    known: BTreeMap<i16, usize>,
    out: RoomLevel,
    sectors: Vec<Sector>,
    walls: Vec<Wall>,
}

pub(crate) fn read(bytes: &[u8], pictures: &DukePictures) -> Result<RoomLevel, String> {
    if !is_duke_map(bytes) {
        return Err("this is no map of Duke Nukem 3D".into());
    }
    let short = |at: usize| i16_at(bytes, at).unwrap_or(0);
    let long = |at: usize| f64::from(i32_at(bytes, at).unwrap_or(0));
    let byte = |at: usize| bytes.get(at).copied().unwrap_or(0);
    let count = u16_at(bytes, 20).map_or(0, usize::from);
    let sector = |i: usize| {
        let at = 22 + i * 40;
        Sector {
            first: short(at) as u16 as usize,
            count: short(at + 2) as u16 as usize,
            levels: [
                (
                    long(at + 4) * SCALE_Z,
                    short(at + 12),
                    short(at + 16),
                    short(at + 18),
                ),
                (
                    long(at + 8) * SCALE_Z,
                    short(at + 14),
                    short(at + 24),
                    short(at + 26),
                ),
            ],
            pans: [
                [byte(at + 22), byte(at + 23)],
                [byte(at + 30), byte(at + 31)],
            ],
            shade: byte(at + 28) as i8,
            kind: short(at + 34) & 0x3fff,
        }
    };
    let sectors: Vec<Sector> = (0..count).map(sector).collect();
    let start = 22 + count * 40;
    let count = u16_at(bytes, start).map_or(0, usize::from);
    let place = |at: usize| DVec2::new(long(at) * SCALE, -long(at + 4) * SCALE);
    let wall = |i: usize| {
        let at = start + 2 + i * 32;
        Wall {
            at: place(at),
            next: short(at + 8) as u16 as usize,
            twin: short(at + 10),
            behind: short(at + 12),
            kind: short(at + 14),
            picture: short(at + 16),
            grate: short(at + 18),
            repeat: [byte(at + 22), byte(at + 23)],
            pan: [byte(at + 24), byte(at + 25)],
        }
    };
    let walls: Vec<Wall> = (0..count).map(wall).collect();
    let mut reader = Reader {
        pictures,
        known: BTreeMap::new(),
        out: RoomLevel::default(),
        sectors,
        walls,
    };
    reader.rooms();
    reader.walls();
    let mut objects = vec![(place(4), long(12) * SCALE_Z, short(16))];
    let start = start + 2 + count * 32;
    let count = u16_at(bytes, start).map_or(0, usize::from);
    for i in 0..count {
        let at = start + 2 + i * 44;
        if short(at + 14) == START_SPRITE {
            objects.push((place(at), long(at + 8) * SCALE_Z + 32.0, short(at + 30)));
        }
    }
    let object = |(at, z, turn): (DVec2, f64, i16)| OldObject {
        class: "info_player_deathmatch",
        at: at.extend(z),
        // A whole turn has 2048 steps and runs with the clock.
        yaw: (-f64::from(turn) * 360.0 / 2048.0).rem_euclid(360.0),
        name: None,
    };
    let mut out = reader.out;
    out.objects = objects.into_iter().map(object).collect();
    Ok(out)
}

impl Reader<'_> {
    fn texture(&mut self, number: i16) -> usize {
        if let Some(&known) = self.known.get(&number) {
            return known;
        }
        let found = self.pictures.picture(number);
        let (picture, holes) = found.map_or((None, false), |(p, h)| (Some(p), h));
        let size = picture.as_ref().map_or([64, 64], |p| p.size);
        self.out.textures.push(OldTexture {
            name: format!("art{number:04}"),
            size,
            picture,
            holes,
        });
        self.known.insert(number, self.out.textures.len() - 1);
        self.out.textures.len() - 1
    }

    fn flat(&mut self, sector: usize, which: usize) -> FlatLook {
        let (_, kind, picture, _) = self.sectors[sector].levels[which];
        let pan = self.sectors[sector].pans[which];
        let texture = self.texture(picture);
        let size = self.out.textures[texture].size;
        let pixel = if kind & FINER != 0 {
            PIXEL * 0.5
        } else {
            PIXEL
        };
        let (mut u, mut v) = (DVec2::X / pixel, -DVec2::Y / pixel);
        if kind & TURNED != 0 {
            (u, v) = (v, u);
        }
        if kind & 16 != 0 {
            u = -u;
        }
        if kind & 32 != 0 {
            v = -v;
        }
        let start = |i: usize| f64::from(pan[i]) / 256.0 * f64::from(size[i]);
        FlatLook {
            texture,
            u: (u, start(0)),
            v: (v, start(1)),
        }
    }

    fn level(&self, sector: usize, which: usize) -> Level2 {
        let s = &self.sectors[sector];
        let (height, kind, _, slant) = s.levels[which];
        let mut out = Level2::flat(height);
        let first = self.walls.get(s.first);
        let next = first.and_then(|w| self.walls.get(w.next));
        if kind & SLOPED != 0
            && let (Some(a), Some(b)) = (first, next)
        {
            // It turns around the first wall and falls into the room.
            let into = -(b.at - a.at).normalize_or_zero().perp();
            out.slope = -into * (f64::from(slant) / 4096.0);
            out.at = a.at;
        }
        out
    }

    fn rooms(&mut self) {
        for i in 0..self.sectors.len() {
            let [ceiling, floor] = [0, 1].map(|w| self.level(i, w));
            let is_shut = ceiling.height - floor.height < 1.0
                && ceiling.slope == DVec2::ZERO
                && floor.slope == DVec2::ZERO;
            let floor_look = Some(self.flat(i, 1));
            let is_open = self.sectors[i].levels[0].1 & OPEN_SKY != 0;
            let ceiling_look = (!is_open).then(|| self.flat(i, 0));
            self.out.rooms.push(Room {
                floor,
                ceiling,
                floor_look,
                ceiling_look,
                light: (1.0 - f64::from(self.sectors[i].shade) / 36.0).clamp(0.08, 1.0),
                moving: if is_shut { Moving::Door } else { Moving::No },
                hurts: 0.0,
            });
        }
    }

    fn walls(&mut self) {
        let mut place: Vec<Option<usize>> = vec![None; self.walls.len()];
        let mut found: Vec<(usize, usize)> = Vec::new();
        for (room, sector) in self.sectors.iter().enumerate() {
            let end = (sector.first + sector.count).min(self.walls.len());
            let own = sector.first..end;
            let outer = self.first_loop(sector.first, end);
            for i in own {
                let door = SIDEWAYS_DOORS.contains(&sector.kind) && !outer.contains(&i);
                let is_there = self.walls.get(self.walls[i].next);
                if !door && is_there.is_some_and(|n| n.at != self.walls[i].at) {
                    place[i] = Some(found.len());
                    found.push((i, room));
                }
            }
        }
        for (i, room) in found {
            let wall = &self.walls[i];
            let twin = usize::try_from(wall.twin).ok();
            let twin = twin.and_then(|t| place.get(t).copied().flatten());
            let behind = usize::try_from(wall.behind).ok();
            let behind = behind.filter(|b| twin.is_some() && *b < self.sectors.len());
            let (from, to) = (wall.at, self.walls[wall.next].at);
            let (kind, grate) = (wall.kind, wall.grate);
            let own = &self.out.rooms[room];
            let own = (own.floor.z(from), own.ceiling.z(from));
            let next = behind.map_or(own, |b| {
                let next = &self.out.rooms[b];
                (next.floor.z(from), next.ceiling.z(from))
            });
            let below = kind & WALL_FROM_BELOW != 0;
            let swapped = kind & WALL_SWAPPED != 0 && twin.is_some();
            let other = if swapped { wall.twin as usize } else { i };
            let picture = wall.picture;
            let full = if below { own.0 } else { own.1 };
            let upper = if below { own.1 } else { next.1 };
            let lower = if below { own.1 } else { next.0 };
            let shows_grate = kind & (WALL_GRATE | WALL_ONE_WAY) != 0;
            let hangs = if below {
                own.0.max(next.0)
            } else {
                own.1.min(next.1)
            };
            let looks = if behind.is_some() {
                let low_picture = self.walls[other].picture;
                [
                    Some(self.look(i, picture, upper, from.distance(to))),
                    shows_grate.then(|| self.look(i, grate, hangs, from.distance(to))),
                    Some(self.look(other, low_picture, lower, from.distance(to))),
                ]
            } else {
                [
                    None,
                    Some(self.look(i, picture, full, from.distance(to))),
                    None,
                ]
            };
            self.out.walls.push(RoomWall {
                from,
                to,
                room,
                twin: twin.filter(|_| behind.is_some()),
                upper: looks[0],
                middle: looks[1],
                lower: looks[2],
                blocks: kind & (WALL_BLOCKS | WALL_ONE_WAY) != 0,
            });
        }
    }

    /// The walls of the outer outline, which comes first.
    fn first_loop(&self, first: usize, end: usize) -> std::ops::Range<usize> {
        let mut last = first;
        while last < end && self.walls[last].next > last {
            last += 1;
        }
        first..(last + 1).min(end)
    }

    fn look(&mut self, wall: usize, picture: i16, anchor: f64, length: f64) -> WallLook {
        let w = &self.walls[wall];
        let (repeat, pan) = (w.repeat.map(f64::from), w.pan.map(f64::from));
        let is_mirrored = w.kind & WALL_MIRRORED != 0;
        let texture = self.texture(picture);
        let tall = f64::from(self.out.textures[texture].size[1]);
        let across = repeat[0].max(1.0) * 8.0 / length.max(1e-6);
        let (u_start, u_per_unit) = if is_mirrored {
            (repeat[0] * 8.0 + pan[0], -across)
        } else {
            (pan[0], across)
        };
        WallLook {
            texture,
            u_start,
            u_per_unit,
            v_start: pan[1] / 256.0 * tall,
            v_per_unit: repeat[1].max(1.0) / 8.0 / PIXEL,
            anchor,
        }
    }
}
