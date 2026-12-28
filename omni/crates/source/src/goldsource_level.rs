//! Reads the parts of a `.bsp` of Quake (version 29) and of Half-Life and its mods (version 30).
//! All offsets come from an untrusted file, so nothing here may index without a check.

use glam::DVec3;

use crate::bsp_telemetry::parse_entity_lump_text;
use crate::vpk::AssetError;

pub(crate) const EMPTY: i32 = -1;
pub(crate) const SOLID: i32 = -2;
pub(crate) const WATER: i32 = -3;
pub(crate) const SLIME: i32 = -4;
pub(crate) const LAVA: i32 = -5;
pub(crate) const SKY: i32 = -6;
const LADDER: i32 = -16;

/// Players of Quake are 56 units high, those of Half-Life and Empires 72.
const QUAKE_SCALE: f64 = 1.3;

pub(crate) struct Node {
    pub normal: DVec3,
    pub distance: f64,
    /// Front and back. Negative numbers are leaves: `-1 - leaf`.
    pub children: [i32; 2],
}

/// One surface you can see.
pub(crate) struct Surface {
    pub normal: DVec3,
    pub distance: f64,
    pub outline: Vec<DVec3>,
    pub look: usize,
    /// How bright the old game drew one of its corners, from 0 to 255.
    pub light: Option<f64>,
}

/// How a texture lies on a surface: `(axis, offset)` for both directions, in its own pixels.
#[derive(Clone, PartialEq)]
pub(crate) struct TextureLook {
    pub axes: [(DVec3, f64); 2],
    pub texture: usize,
}

pub(crate) struct Texture<'a> {
    pub name: String,
    pub size: [u32; 2],
    /// From the size and offsets on, if the picture is in the map itself.
    pub record: Option<&'a [u8]>,
}

/// The world is the first part; all others belong to objects.
pub(crate) struct Part {
    pub min: DVec3,
    pub max: DVec3,
    pub root: i32,
    pub surfaces: std::ops::Range<usize>,
}

pub(crate) struct Level<'a> {
    pub is_quake: bool,
    pub scale: f64,
    pub nodes: Vec<Node>,
    leaves: Vec<i32>,
    pub surfaces: Vec<Option<Surface>>,
    pub looks: Vec<TextureLook>,
    pub textures: Vec<Texture<'a>>,
    pub parts: Vec<Part>,
    pub objects: Vec<Vec<(String, String)>>,
}

pub(crate) fn is_goldsource(data: &[u8]) -> bool {
    matches!(data.get(..4), Some([29 | 30, 0, 0, 0]))
}

fn number(data: &[u8], at: usize) -> Option<i32> {
    Some(i32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn index(data: &[u8], at: usize) -> Option<usize> {
    usize::try_from(number(data, at)?).ok()
}

fn short(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?))
}

fn float(data: &[u8], at: usize) -> Option<f64> {
    let value = f32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?);
    value.is_finite().then_some(f64::from(value))
}

fn vector(data: &[u8], at: usize) -> Option<DVec3> {
    let [x, y, z] = [at, at + 4, at + 8].map(|at| float(data, at));
    Some(DVec3::new(x?, y?, z?))
}

pub(crate) fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    bytes[..end].iter().map(|b| char::from(*b)).collect()
}

impl<'a> Level<'a> {
    pub(crate) fn read(data: &'a [u8]) -> Result<Self, AssetError> {
        let refuse = |why: &str| AssetError::InvalidFormat(why.to_owned());
        if !is_goldsource(data) {
            return Err(refuse("this is not a map of Half-Life or Quake"));
        }
        let is_quake = data[0] == 29;
        let scale = if is_quake { QUAKE_SCALE } else { 1.0 };
        let part = |i: usize| -> &'a [u8] {
            let (at, len) = (index(data, 4 + i * 8), index(data, 8 + i * 8));
            let range = at.zip(len).and_then(|(at, len)| {
                let end = at.checked_add(len)?.min(data.len());
                data.get(at..end)
            });
            range.unwrap_or(&[])
        };
        let (mut objects, mut planes) = (part(0), part(1));
        // Blue Shift has these two the other way round.
        if !objects.trim_ascii_start().starts_with(b"{")
            && planes.trim_ascii_start().starts_with(b"{")
        {
            std::mem::swap(&mut objects, &mut planes);
        }
        let planes: Vec<(DVec3, f64)> = planes
            .chunks_exact(20)
            .map(|p| {
                let normal = vector(p, 0).unwrap_or(DVec3::ZERO).normalize_or_zero();
                (normal, float(p, 12).unwrap_or(0.0) * scale)
            })
            .collect();
        let corners: Vec<Option<DVec3>> = part(3)
            .chunks_exact(12)
            .map(|v| Some(vector(v, 0)? * scale))
            .collect();
        let edges = part(12);
        let corner = |turn: i32| {
            let edge = usize::try_from(turn.unsigned_abs()).ok()?;
            let end = short(edges, edge.checked_mul(4)? + if turn < 0 { 2 } else { 0 })?;
            *corners.get(usize::from(end))?
        };
        let turns = part(13);
        let (shine, bytes) = (part(8), if is_quake { 1 } else { 3 });
        let light = |f: &[u8]| {
            let at = index(f, 16)?;
            let sample = shine.get(at..at.checked_add(bytes)?)?;
            let sum: f64 = sample.iter().map(|b| f64::from(*b)).sum();
            Some(sum / bytes as f64)
        };
        let surface = |f: &[u8]| {
            let (normal, distance) = *planes.get(usize::from(short(f, 0)?))?;
            let turn = if short(f, 2)? == 0 { 1.0 } else { -1.0 };
            let (first, count) = (index(f, 4)?, usize::from(short(f, 8)?));
            let outline: Option<Vec<DVec3>> = (first..first.checked_add(count)?)
                .map(|i| corner(number(turns, i.checked_mul(4)?)?))
                .collect();
            Some(Surface {
                normal: normal * turn,
                distance: distance * turn,
                outline: outline.filter(|o| o.len() >= 3)?,
                look: usize::from(short(f, 10)?),
                light: light(f),
            })
        };
        let nodes = part(5).chunks_exact(24).map(|n| {
            let plane = index(n, 0).and_then(|i| planes.get(i).copied());
            let (normal, distance) = plane.unwrap_or_default();
            let child = |at| short(n, at).map_or(-1, |c| i32::from(c.cast_signed()));
            Node {
                normal,
                distance,
                children: [child(4), child(6)],
            }
        });
        let looks = part(6).chunks_exact(40).map(|t| {
            let axis = |at: usize| {
                let axis = vector(t, at).unwrap_or(DVec3::ZERO) / scale;
                (axis, float(t, at + 12).unwrap_or(0.0))
            };
            TextureLook {
                axes: [axis(0), axis(16)],
                texture: index(t, 32).unwrap_or(usize::MAX),
            }
        });
        let parts = part(14).chunks_exact(64).map(|m| {
            let at = |at| vector(m, at).unwrap_or(DVec3::ZERO) * scale;
            let first = index(m, 56).unwrap_or(0);
            Part {
                min: at(0),
                max: at(12),
                root: number(m, 36).unwrap_or(-1),
                surfaces: first..first.saturating_add(index(m, 60).unwrap_or(0)),
            }
        });
        let level = Self {
            is_quake,
            scale,
            nodes: nodes.collect(),
            leaves: part(10)
                .chunks_exact(28)
                .map(|l| number(l, 0).unwrap_or(SOLID))
                .collect(),
            surfaces: part(7).chunks_exact(20).map(surface).collect(),
            looks: looks.collect(),
            textures: read_textures(part(2)),
            parts: parts.collect(),
            objects: parse_entity_lump_text(&text(objects)),
        };
        if level.nodes.is_empty() || level.parts.is_empty() {
            return Err(refuse("nothing of the walls and the ground is left"));
        }
        Ok(level)
    }

    /// What the space of a leaf is filled with; `child` is a negative number of a node.
    pub(crate) fn contents(&self, child: i32) -> i32 {
        let leaf = usize::try_from(-1 - i64::from(child)).ok();
        match leaf.and_then(|i| self.leaves.get(i)) {
            Some(&c @ (SOLID | WATER | SLIME | LAVA | SKY | LADDER)) => c,
            // Water that flows.
            Some(-14..=-9) => WATER,
            Some(_) => EMPTY,
            None => SOLID,
        }
    }
}

fn read_textures(data: &[u8]) -> Vec<Texture<'_>> {
    let count = index(data, 0).unwrap_or(0).min(data.len() / 4);
    let one = |i: usize| {
        let record = data.get(index(data, 4 + i * 4)?..)?;
        let (name, width, height) = (record.get(..16)?, number(record, 16)?, number(record, 20)?);
        let side = |v: i32| u32::try_from(v).ok().filter(|v| (1..=4096).contains(v));
        Some(Texture {
            name: text(name).to_ascii_lowercase(),
            size: [side(width)?, side(height)?],
            record: (number(record, 24)? > 0).then_some(record),
        })
    };
    let missing = || Texture {
        name: String::new(),
        size: [64, 64],
        record: None,
    };
    (0..count).map(|i| one(i).unwrap_or_else(missing)).collect()
}
