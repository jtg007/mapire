//! Pictures of Half-Life and Quake: in the map itself or in `.wad` files next to it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::goldsource_level::{Texture, text};
use crate::old_textures::Picture;

const LARGEST_WAD: u64 = 256 << 20;

/// 16 rows of 16 colors from dark to bright, close to those of Quake. Used if the game's own
/// `palette.lmp` is not there.
const QUAKE_ROWS: [([u8; 3], [u8; 3]); 16] = [
    ([0, 0, 0], [235, 235, 235]),
    ([15, 11, 7], [143, 111, 35]),
    ([11, 11, 15], [139, 139, 203]),
    ([0, 0, 0], [107, 107, 15]),
    ([7, 0, 0], [127, 0, 0]),
    ([19, 19, 0], [175, 103, 35]),
    ([35, 19, 7], [255, 243, 27]),
    ([11, 7, 0], [227, 179, 151]),
    ([171, 139, 163], [7, 0, 0]),
    ([187, 115, 159], [7, 0, 0]),
    ([219, 195, 187], [15, 11, 7]),
    ([111, 131, 123], [0, 7, 0]),
    ([255, 243, 27], [11, 7, 0]),
    ([0, 0, 255], [0, 0, 11]),
    ([43, 0, 0], [255, 243, 147]),
    ([167, 123, 59], [255, 255, 255]),
];

fn quake_palette(map: &Path) -> Vec<u8> {
    let folders = map.parent().into_iter().flat_map(Path::ancestors).take(3);
    for folder in folders {
        for name in ["gfx/palette.lmp", "palette.lmp"] {
            if let Ok(bytes) = fs::read(folder.join(name))
                && bytes.len() == 768
            {
                return bytes;
            }
        }
    }
    let mut out = Vec::with_capacity(768);
    for (from, to) in QUAKE_ROWS {
        for step in 0..16u32 {
            for c in 0..3 {
                let mixed = u32::from(from[c]) * (15 - step) + u32::from(to[c]) * step;
                out.push((mixed / 15) as u8);
            }
        }
    }
    out
}

/// Finds pictures by the name of the texture.
pub(crate) struct Pictures {
    /// From the size and offsets on, like in a map.
    from_wads: BTreeMap<String, Vec<u8>>,
    /// Quake has one palette for everything, Half-Life one per picture.
    palette: Option<Vec<u8>>,
}

impl Pictures {
    /// `wads` is the list the map remembers, with folders of the author's computer.
    pub(crate) fn new(map: &Path, wads: &str, is_quake: bool) -> Self {
        let mut from_wads = BTreeMap::new();
        for wad in wads.split(';').map(str::trim).filter(|w| !w.is_empty()) {
            let name = wad.rsplit(['/', '\\']).next().unwrap_or(wad);
            for file in find_wad(map, name) {
                read_wad(&file, &mut from_wads);
            }
        }
        Self {
            from_wads,
            palette: is_quake.then(|| quake_palette(map)),
        }
    }

    pub(crate) fn find(&self, texture: &Texture<'_>, holes: bool) -> Option<Picture> {
        let own = texture.record;
        let record = own.or_else(|| self.from_wads.get(&texture.name).map(Vec::as_slice))?;
        self.decode(record, holes)
    }

    fn decode(&self, record: &[u8], holes: bool) -> Option<Picture> {
        let number = |at: usize| {
            let bytes = record.get(at..at + 4)?.try_into().ok()?;
            usize::try_from(u32::from_le_bytes(bytes)).ok()
        };
        let (w, h) = (number(16)?, number(20)?);
        if !(1..=4096).contains(&w) || !(1..=4096).contains(&h) {
            return None;
        }
        let first = number(24)?;
        let pixels = record.get(first..first.checked_add(w * h)?)?;
        let palette = match &self.palette {
            Some(palette) => palette.as_slice(),
            None => {
                let start = number(36)?.checked_add((w / 8) * (h / 8) + 2)?;
                record.get(start..start.checked_add(768)?)?
            }
        };
        let mut rgba = Vec::with_capacity(w * h * 4);
        for (i, &pixel) in pixels.iter().enumerate() {
            if holes && pixel == 255 {
                // The color for holes is a loud blue; the one beside it keeps the edges clean.
                let near = if i > 0 {
                    &rgba[(i - 1) * 4..][..3]
                } else {
                    &[90, 90, 90][..]
                };
                let near = [near[0], near[1], near[2], 0];
                rgba.extend(near);
            } else {
                let c = usize::from(pixel) * 3;
                rgba.extend([palette[c], palette[c + 1], palette[c + 2], 255]);
            }
        }
        let size = [w as u32, h as u32];
        Some(Picture { size, rgba })
    }
}

/// A `.wad` lies next to the map, next to its `maps` folder, or in the folder of the game.
fn find_wad(map: &Path, name: &str) -> Vec<PathBuf> {
    let Some(folder) = map.parent() else {
        return Vec::new();
    };
    let mut places = vec![folder.to_path_buf()];
    if let Some(game) = folder.parent().filter(|p| !p.as_os_str().is_empty()) {
        places.push(game.to_path_buf());
        places.push(game.join("textures"));
        if let Some(root) = game.parent().filter(|p| !p.as_os_str().is_empty()) {
            places.extend(["valve", "cstrike", "tfc", "dod"].map(|dir| root.join(dir)));
        }
    }
    let same = |file: &PathBuf| {
        let own = file.file_name().and_then(|n| n.to_str());
        own.is_some_and(|own| own.eq_ignore_ascii_case(name))
    };
    let in_place = |place: &PathBuf| {
        let entries = fs::read_dir(place).ok()?;
        entries.flatten().take(20_000).map(|e| e.path()).find(same)
    };
    places.iter().filter_map(in_place).take(1).collect()
}

fn read_wad(file: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
    if fs::metadata(file).map_or(true, |m| m.len() > LARGEST_WAD) {
        return;
    }
    let Ok(data) = fs::read(file) else {
        return;
    };
    let number = |at: usize| {
        let bytes = data.get(at..at + 4)?.try_into().ok()?;
        usize::try_from(u32::from_le_bytes(bytes)).ok()
    };
    if !(data.starts_with(b"WAD3") || data.starts_with(b"WAD2")) {
        return;
    }
    let (count, list) = (number(4).unwrap_or(0), number(8).unwrap_or(data.len()));
    for entry in data.get(list..).unwrap_or(&[]).chunks_exact(32).take(count) {
        let at = |at: usize| {
            let bytes = entry[at..at + 4].try_into().unwrap_or([0; 4]);
            u32::from_le_bytes(bytes) as usize
        };
        let (start, size) = (at(0), at(4));
        let picture = start.checked_add(size).and_then(|end| data.get(start..end));
        // 0x43 and 0x44 are wall textures; packed ones were never used.
        if let Some(picture) = picture.filter(|_| matches!(entry[12], 0x43 | 0x44)) {
            let name = text(&entry[16..32]).to_ascii_lowercase();
            out.entry(name).or_insert_with(|| picture.to_vec());
        }
    }
}
