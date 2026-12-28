//! Reads `.wad` files of Doom, Doom II and games on the same engine.

use std::collections::BTreeMap;

use crate::old_textures::Picture;

const MOST_LUMPS: usize = 200_000;
const LARGEST_SIDE: usize = 4096;

/// Names of the parts of one map, in this order after the name of the map.
pub(crate) const MAP_PARTS: &[&str] = &[
    "THINGS", "LINEDEFS", "SIDEDEFS", "VERTEXES", "SEGS", "SSECTORS", "NODES", "SECTORS", "REJECT",
    "BLOCKMAP", "BEHAVIOR", "SCRIPTS", "TEXTMAP", "ZNODES", "ENDMAP", "DIALOGUE",
];

#[derive(Clone)]
pub(crate) struct Lump<'a> {
    pub name: String,
    pub bytes: &'a [u8],
}

pub(crate) fn u16_at(bytes: &[u8], at: usize) -> Option<u16> {
    let two = bytes.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([two[0], two[1]]))
}

pub(crate) fn i16_at(bytes: &[u8], at: usize) -> Option<i16> {
    u16_at(bytes, at).map(|v| v as i16)
}

pub(crate) fn i32_at(bytes: &[u8], at: usize) -> Option<i32> {
    let four = bytes.get(at..at.checked_add(4)?)?;
    Some(i32::from_le_bytes([four[0], four[1], four[2], four[3]]))
}

/// A name of up to eight letters in capitals.
pub(crate) fn name_at(bytes: &[u8], at: usize) -> String {
    let end = at.saturating_add(8).min(bytes.len());
    let raw = bytes.get(at..end).unwrap_or_default();
    let raw = raw.split(|b| *b == 0).next().unwrap_or_default();
    String::from_utf8_lossy(raw).to_ascii_uppercase()
}

pub(crate) fn is_wad(bytes: &[u8]) -> bool {
    bytes.starts_with(b"IWAD") || bytes.starts_with(b"PWAD")
}

/// Everything in the file, in its order. Broken entries are empty.
pub(crate) fn lumps(bytes: &[u8]) -> Vec<Lump<'_>> {
    let count = i32_at(bytes, 4).unwrap_or(0).max(0) as usize;
    let table = i32_at(bytes, 8).unwrap_or(0).max(0) as usize;
    let mut out = Vec::new();
    for i in 0..count.min(MOST_LUMPS) {
        let at = table + i * 16;
        let (Some(start), Some(size)) = (i32_at(bytes, at), i32_at(bytes, at + 4)) else {
            break;
        };
        let start = usize::try_from(start).unwrap_or(usize::MAX);
        let size = usize::try_from(size).unwrap_or(0);
        let end = start.saturating_add(size);
        out.push(Lump {
            name: name_at(bytes, at + 8),
            bytes: bytes.get(start..end).unwrap_or_default(),
        });
    }
    out
}

/// Where the maps of the file start: the lump right before their first part.
pub(crate) fn map_starts(lumps: &[Lump<'_>]) -> Vec<usize> {
    let is_start = |i: &usize| {
        let next = lumps.get(i + 1).map(|l| l.name.as_str());
        !MAP_PARTS.contains(&lumps[*i].name.as_str()) && matches!(next, Some("THINGS" | "TEXTMAP"))
    };
    (0..lumps.len()).filter(is_start).collect()
}

/// The parts of the map that starts at `start`.
pub(crate) fn map_parts<'a>(lumps: &[Lump<'a>], start: usize) -> BTreeMap<String, &'a [u8]> {
    let parts = lumps[start + 1..].iter();
    let parts = parts.take_while(|l| MAP_PARTS.contains(&l.name.as_str()));
    parts.map(|l| (l.name.clone(), l.bytes)).collect()
}

/// Writes a new file with these lumps.
pub(crate) fn write(lumps: &[Lump<'_>]) -> Vec<u8> {
    let mut out = b"PWAD\0\0\0\0\0\0\0\0".to_vec();
    let mut table = Vec::new();
    for lump in lumps {
        table.extend((out.len() as u32).to_le_bytes());
        table.extend((lump.bytes.len() as u32).to_le_bytes());
        let mut name = [0u8; 8];
        for (to, from) in name.iter_mut().zip(lump.name.bytes()) {
            *to = from;
        }
        table.extend(name);
        out.extend(lump.bytes);
    }
    let at = (out.len() as u32).to_le_bytes();
    out[4..8].copy_from_slice(&(lumps.len() as u32).to_le_bytes());
    out[8..12].copy_from_slice(&at);
    out.extend(table);
    out
}

/// Pictures for walls and floors.
pub(crate) struct DoomPictures<'a> {
    palette: &'a [u8],
    by_name: BTreeMap<String, &'a [u8]>,
    flats: BTreeMap<String, &'a [u8]>,
    patches: Vec<String>,
    walls: BTreeMap<String, &'a [u8]>,
}

impl<'a> DoomPictures<'a> {
    pub(crate) fn new(lumps: &[Lump<'a>]) -> Self {
        let mut out = Self {
            palette: &[],
            by_name: BTreeMap::new(),
            flats: BTreeMap::new(),
            patches: Vec::new(),
            walls: BTreeMap::new(),
        };
        let mut in_flats = false;
        for lump in lumps {
            let name = lump.name.as_str();
            match name {
                "F_START" | "FF_START" => in_flats = true,
                "F_END" | "FF_END" => in_flats = false,
                "PLAYPAL" if lump.bytes.len() >= 768 => out.palette = &lump.bytes[..768],
                "PNAMES" => {
                    let count = i32_at(lump.bytes, 0).unwrap_or(0).max(0) as usize;
                    let count = count.min(lump.bytes.len() / 8);
                    out.patches = (0..count).map(|i| name_at(lump.bytes, 4 + i * 8)).collect();
                }
                "TEXTURE1" | "TEXTURE2" => {
                    if name == "TEXTURE1" {
                        // The numbers in an older list mean other patches.
                        out.walls.clear();
                    }
                    let count = i32_at(lump.bytes, 0).unwrap_or(0).max(0) as usize;
                    for i in 0..count.min(lump.bytes.len() / 4) {
                        let at = i32_at(lump.bytes, 4 + i * 4).unwrap_or(-1);
                        let Some(entry) =
                            usize::try_from(at).ok().and_then(|at| lump.bytes.get(at..))
                        else {
                            continue;
                        };
                        out.walls.insert(name_at(entry, 0), entry);
                    }
                }
                _ if in_flats && lump.bytes.len() >= 4096 => {
                    out.flats.insert(lump.name.clone(), lump.bytes);
                }
                _ => {
                    out.by_name.insert(lump.name.clone(), lump.bytes);
                }
            }
        }
        out
    }

    fn color(&self, index: u8) -> [u8; 4] {
        let at = usize::from(index) * 3;
        match self.palette.get(at..at + 3) {
            Some(c) => [c[0], c[1], c[2], 255],
            None => [index, index, index, 255],
        }
    }

    pub(crate) fn flat(&self, name: &str) -> Option<Picture> {
        let bytes = self.flats.get(name)?;
        let side = match bytes.len() {
            0..4096 => return None,
            16384 => 128u32,
            65536 => 256,
            _ => 64,
        };
        let count = (side * side) as usize;
        let rgba = bytes[..count].iter().flat_map(|&i| self.color(i));
        Some(Picture {
            size: [side, side],
            rgba: rgba.collect(),
        })
    }

    /// Size of a wall picture, even if some of its parts are missing.
    pub(crate) fn wall_size(&self, name: &str) -> Option<[u32; 2]> {
        let entry = self.walls.get(name)?;
        let side = |at| Some(u32::from(u16_at(entry, at)?)).filter(|s| (1..=4096).contains(s));
        Some([side(12)?, side(14)?])
    }

    /// The picture of a wall, put together from its patches.
    pub(crate) fn wall(&self, name: &str) -> Option<Picture> {
        let entry = self.walls.get(name)?;
        let size = self.wall_size(name)?;
        let mut rgba = vec![0u8; (size[0] * size[1] * 4) as usize];
        let count = usize::from(u16_at(entry, 20)?);
        let mut drawn = 0;
        for i in 0..count {
            let at = 22 + i * 10;
            let (Some(x), Some(y), Some(patch)) = (
                i16_at(entry, at),
                i16_at(entry, at + 2),
                u16_at(entry, at + 4),
            ) else {
                break;
            };
            let patch = self.patches.get(usize::from(patch));
            let patch = patch.and_then(|name| self.by_name.get(name));
            if let Some(patch) = patch {
                drawn += usize::from(self.draw(patch, [x.into(), y.into()], size, &mut rgba));
            }
        }
        (drawn > 0).then_some(Picture { size, rgba })
    }

    /// Draws a picture made of columns.
    fn draw(&self, patch: &[u8], place: [i32; 2], size: [u32; 2], rgba: &mut [u8]) -> bool {
        let Some(width) = u16_at(patch, 0).map(usize::from) else {
            return false;
        };
        if width == 0 || width > LARGEST_SIDE {
            return false;
        }
        for column in 0..width {
            let start = i32_at(patch, 8 + column * 4).unwrap_or(-1);
            let Ok(mut at) = usize::try_from(start) else {
                return false;
            };
            let x = place[0] + column as i32;
            let mut last = -1i32;
            while let Some(&row) = patch.get(at) {
                if row == 255 {
                    break;
                }
                // Tall pictures count on from the last start.
                let row = i32::from(row);
                let top = if row <= last { last + row } else { row };
                last = top;
                let Some(&length) = patch.get(at + 1) else {
                    break;
                };
                for k in 0..usize::from(length) {
                    let Some(&color) = patch.get(at + 3 + k) else {
                        break;
                    };
                    let y = place[1] + top + k as i32;
                    if (0..size[0] as i32).contains(&x) && (0..size[1] as i32).contains(&y) {
                        let to = ((y as u32 * size[0] + x as u32) * 4) as usize;
                        rgba[to..to + 4].copy_from_slice(&self.color(color));
                    }
                }
                at += usize::from(length) + 4;
            }
        }
        true
    }
}
