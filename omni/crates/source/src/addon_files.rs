//! Files that come along with a map of another game: workshop files of Garry's Mod (`.gma`) and
//! folders with textures, models and sounds next to the `maps` folder.

use std::fs;
use std::path::{Path, PathBuf};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::bsp_decompile_pak::is_safe_custom_asset_parts;
use crate::lzma_decode::decode_lzma;
use crate::vpk::AssetError;

/// Larger than any workshop file.
const MOST_BYTES: usize = 2 << 30;
const MOST_FILES: usize = 40_000;
/// First byte of a file packed with LZMA, as old workshop files are.
const LZMA_START: u8 = 0x5d;

/// One file in a `.gma`.
struct Packed<'a> {
    name: String,
    data: &'a [u8],
}

/// Unpacks a workshop file into `into` and returns the maps in it, the largest first.
pub fn unpack_gma(gma: &Path, into: &Path) -> Result<Vec<PathBuf>, AssetError> {
    let data = fs::read(gma)?;
    let unpacked;
    let data = if data.first() == Some(&LZMA_START) {
        unpacked = unpack_whole(&data).ok_or_else(damaged)?;
        &unpacked[..]
    } else {
        &data[..]
    };
    let mut maps = Vec::new();
    for file in list_files(data)? {
        let low = file.name.replace('\\', "/").to_ascii_lowercase();
        let map = low.strip_prefix("maps/").filter(|n| n.ends_with(".bsp"));
        let parts = if let Some(name) = map {
            let odd = |c: char| !(c.is_ascii_alphanumeric() || "_-.".contains(c));
            if name.contains(odd) || name.starts_with('.') {
                continue;
            }
            vec!["maps".to_owned(), name.to_owned()]
        } else if let Some(parts) = is_safe_custom_asset_parts(&low) {
            parts.iter().map(|p| (*p).to_owned()).collect()
        } else {
            continue;
        };
        let target = parts.iter().fold(into.to_path_buf(), |dir, p| dir.join(p));
        if let Some(folder) = target.parent() {
            fs::create_dir_all(folder)?;
        }
        atomic_write_bytes(&target, file.data)?;
        if map.is_some() {
            maps.push((file.data.len(), target));
        }
    }
    maps.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(maps.into_iter().map(|(_, path)| path).collect())
}

fn damaged() -> AssetError {
    AssetError::InvalidFormat("this workshop file is damaged".to_owned())
}

fn unpack_whole(data: &[u8]) -> Option<Vec<u8>> {
    let size = u64::from_le_bytes(data.get(5..13)?.try_into().ok()?);
    let size = usize::try_from(size).ok().filter(|s| *s <= MOST_BYTES)?;
    decode_lzma(&data[..5], &data[13..], size)
}

fn list_files(data: &[u8]) -> Result<Vec<Packed<'_>>, AssetError> {
    if !data.starts_with(b"GMAD") {
        let text = "this is not a workshop file of Garry's Mod";
        return Err(AssetError::InvalidFormat(text.to_owned()));
    }
    read_list(data).ok_or_else(damaged)
}

fn read_list(data: &[u8]) -> Option<Vec<Packed<'_>>> {
    let version = *data.get(4)?;
    let mut at = 5 + 16;
    let text = |at: &mut usize| {
        let rest = data.get(*at..)?;
        let end = rest.iter().position(|b| *b == 0)?;
        *at += end + 1;
        Some(String::from_utf8_lossy(&rest[..end]).into_owned())
    };
    // A list of required content, then name, description and author.
    while version > 1 && !text(&mut at)?.is_empty() {}
    for _ in 0..3 {
        text(&mut at)?;
    }
    at += 4;
    let mut sizes = Vec::new();
    loop {
        let number = data.get(at..at + 4)?;
        at += 4;
        if number == [0; 4] || sizes.len() >= MOST_FILES {
            break;
        }
        let name = text(&mut at)?;
        let size = i64::from_le_bytes(data.get(at..at + 8)?.try_into().ok()?);
        sizes.push((name, usize::try_from(size).ok()?));
        at += 12;
    }
    let mut files = Vec::with_capacity(sizes.len());
    for (name, size) in sizes {
        // The end of a file that was cut off is missing; the rest is still good.
        let Some(bytes) = at.checked_add(size).and_then(|end| data.get(at..end)) else {
            break;
        };
        files.push(Packed { name, data: bytes });
        at += size;
    }
    Some(files)
}

/// The folder of the addon a map lies in, if it brings textures, models or sounds of its own.
/// A whole game has far more of them than its maps need, so it does not count.
pub fn addon_folder(bsp: &Path) -> Option<PathBuf> {
    let maps = bsp.parent()?;
    if !maps.file_name()?.eq_ignore_ascii_case("maps") {
        return None;
    }
    let root = maps.parent()?;
    let has = |name: &str| root.join(name).is_dir();
    let is_game = root.join("gameinfo.txt").exists() || has("bin");
    (!is_game && (has("materials") || has("models") || has("sound"))).then(|| root.to_path_buf())
}

/// Copies the textures, models and sounds of an addon into `into`, but never over a file that is
/// there already. Returns how many files that were.
pub fn copy_addon(addon: &Path, into: &Path) -> Result<usize, AssetError> {
    let mut open: Vec<PathBuf> = ["materials", "models", "sound", "scripts", "particles"]
        .iter()
        .map(|dir| addon.join(dir))
        .collect();
    let (mut count, mut bytes, mut seen) = (0, 0u64, 0);
    while let Some(folder) = open.pop() {
        let Ok(entries) = fs::read_dir(&folder) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            let (path, kind) = (entry.path(), entry.file_type()?);
            seen += 1;
            if seen > MOST_FILES {
                return Ok(count);
            }
            if kind.is_dir() {
                open.push(path);
                continue;
            }
            let name = path.strip_prefix(addon).ok().map(Path::to_string_lossy);
            let name = name
                .unwrap_or_default()
                .replace('\\', "/")
                .to_ascii_lowercase();
            let Some(parts) = is_safe_custom_asset_parts(&name).filter(|_| kind.is_file()) else {
                continue;
            };
            let target = parts.iter().fold(into.to_path_buf(), |dir, p| dir.join(p));
            bytes += entry.metadata().map_or(0, |m| m.len());
            if target.exists() || bytes > MOST_BYTES as u64 {
                continue;
            }
            if let Some(folder) = target.parent() {
                fs::create_dir_all(folder)?;
            }
            fs::copy(&path, &target)?;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gma(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = b"GMAD\x03".to_vec();
        out.extend([0; 16]);
        out.extend(b"\0My addon\0text\0author\0\x01\0\0\0");
        for (i, (name, data)) in files.iter().enumerate() {
            out.extend((i as u32 + 1).to_le_bytes());
            out.extend(name.as_bytes());
            out.push(0);
            out.extend((data.len() as i64).to_le_bytes());
            out.extend([0; 4]);
        }
        out.extend([0; 4]);
        files.iter().for_each(|(_, data)| out.extend(*data));
        out
    }

    #[test]
    fn a_workshop_file_is_unpacked_and_cannot_write_elsewhere() {
        let dir = std::env::temp_dir().join(format!("omni_addon_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (file, into) = (dir.join("a.gma"), dir.join("out"));
        let data = gma(&[
            ("maps/small.bsp", b"VBSP"),
            ("maps/gm_big.bsp", b"VBSP...."),
            ("materials/my/wall.vmt", b"text"),
            ("materials/../../evil.vmt", b"evil"),
            ("maps/../../evil.bsp", b"evil"),
            ("lua/autorun/x.lua", b"print()"),
        ]);
        fs::write(&file, &data).unwrap();
        let maps = unpack_gma(&file, &into).unwrap();
        let names: Vec<_> = maps.iter().filter_map(|m| m.file_name()).collect();
        assert_eq!(names, ["gm_big.bsp", "small.bsp"]);
        assert!(into.join("materials/my/wall.vmt").is_file());
        assert!(!dir.join("evil.vmt").exists() && !dir.join("evil.bsp").exists());
        assert!(!into.join("lua").exists());

        assert_eq!(addon_folder(&maps[0]), Some(into.clone()));
        let project = dir.join("project");
        assert_eq!(copy_addon(&into, &project).unwrap(), 1);
        assert_eq!(copy_addon(&into, &project).unwrap(), 0, "never overwrites");
        for end in 0..data.len() {
            let _ = read_list(&data[..end]);
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
