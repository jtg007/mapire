//! Files of old games with many maps in them: `.wad` of Doom and `.grp` of Duke Nukem 3D.

use std::fs;
use std::path::{Path, PathBuf};

use crate::doom_wad::{Lump, MAP_PARTS, i32_at, is_wad, lumps, map_starts, write};
use crate::duke_level::is_duke_map;
use crate::old_textures::file_name;
use crate::vpk::AssetError;

const GROUP: &[u8] = b"KenSilverman";
const LARGEST: u64 = 512 << 20;

fn broken(text: impl Into<String>) -> AssetError {
    AssetError::InvalidFormat(text.into())
}

pub(crate) fn is_group(bytes: &[u8]) -> bool {
    bytes.starts_with(GROUP)
}

/// Names and contents of a `.grp`.
pub(crate) fn group_files(bytes: &[u8]) -> Vec<(String, &[u8])> {
    let count = i32_at(bytes, 12).unwrap_or(0).max(0) as usize;
    let count = count.min(bytes.len() / 16);
    let mut at = 16 + count * 16;
    let mut out = Vec::new();
    for i in 0..count {
        let entry = &bytes[(16 + i * 16).min(bytes.len())..];
        let Some(size) = i32_at(entry, 12).and_then(|s| usize::try_from(s).ok()) else {
            break;
        };
        let name = entry[..12].split(|b| *b == 0).next().unwrap_or_default();
        let name = String::from_utf8_lossy(name).trim().to_owned();
        let end = at.saturating_add(size);
        out.push((name, bytes.get(at..end).unwrap_or_default()));
        at = end;
    }
    out
}

fn write_group(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = GROUP.to_vec();
    out.extend((files.len() as u32).to_le_bytes());
    for (name, bytes) in files {
        let mut field = [0u8; 12];
        for (to, from) in field.iter_mut().zip(name.bytes()) {
            *to = from;
        }
        out.extend(field);
        out.extend((bytes.len() as u32).to_le_bytes());
    }
    for (_, bytes) in files {
        out.extend(bytes);
    }
    out
}

/// `true` if the ending says that the file belongs to Doom, Duke Nukem 3D or a relative.
pub fn is_old_package(path: &Path) -> bool {
    let ending = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    ["wad", "grp", "map"]
        .iter()
        .any(|known| ending.eq_ignore_ascii_case(known))
}

fn load(path: &Path) -> Result<Vec<u8>, AssetError> {
    if fs::metadata(path)?.len() > LARGEST {
        return Err(broken("the file is too large"));
    }
    Ok(fs::read(path)?)
}

fn stem(name: &str) -> String {
    let stem = Path::new(name).file_stem().and_then(|s| s.to_str());
    stem.unwrap_or("map").to_owned()
}

fn names_of(path: &Path, bytes: &[u8]) -> Vec<String> {
    if is_wad(bytes) {
        return crate::doom_level::map_names(&lumps(bytes));
    }
    if is_group(bytes) {
        let files = group_files(bytes).into_iter();
        let maps = files.filter(|(_, content)| is_duke_map(content));
        return maps
            .map(|(name, _)| stem(&name).to_ascii_uppercase())
            .collect();
    }
    if is_duke_map(bytes) {
        return vec![stem(&path.to_string_lossy())];
    }
    Vec::new()
}

/// Names of the maps in a `.wad`, `.grp` or `.map` of an old game.
pub fn maps_in_package(path: &Path) -> Result<Vec<String>, AssetError> {
    Ok(names_of(path, &load(path)?))
}

/// Files next to `path` with one of these endings, in the order of their names.
fn neighbors(path: &Path, endings: &[&str]) -> Vec<PathBuf> {
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty());
    let Ok(all) = fs::read_dir(folder.unwrap_or(Path::new("."))) else {
        return Vec::new();
    };
    let is_wanted = |p: &PathBuf| {
        let ending = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        p != path && endings.iter().any(|e| ending.eq_ignore_ascii_case(e))
    };
    let mut out: Vec<PathBuf> = all
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(is_wanted)
        .collect();
    out.sort();
    out
}

/// Writes one map with the pictures it needs, also from the main file of the game if that lies
/// next to it, into `folder`. Without `wanted` it takes the first map. Returns the new file.
pub fn unpack_old_map(
    path: &Path,
    wanted: Option<&str>,
    folder: &Path,
) -> Result<PathBuf, AssetError> {
    let bytes = load(path)?;
    let names = names_of(path, &bytes);
    let picked = match wanted.map(str::trim).filter(|w| !w.is_empty()) {
        Some(wanted) => names.iter().position(|n| n.eq_ignore_ascii_case(wanted)),
        None => (!names.is_empty()).then_some(0),
    };
    let Some(picked) = picked else {
        return Err(broken(match wanted {
            Some(wanted) if !names.is_empty() => {
                format!("there is no map `{wanted}`; it has {}", names.join(", "))
            }
            _ => "there is no map of Doom or Duke Nukem 3D in it".to_owned(),
        }));
    };
    fs::create_dir_all(folder)?;
    let name = file_name(&names[picked]);
    if is_wad(&bytes) {
        let file = folder.join(format!("{name}.wad"));
        fs::write(&file, one_doom_map(path, &bytes, picked))?;
        return Ok(file);
    }
    let file = folder.join(format!("{name}.grp"));
    fs::write(&file, one_duke_map(path, &bytes, &names[picked])?)?;
    Ok(file)
}

fn is_picture(lump: &Lump<'_>) -> bool {
    !lump.name.starts_with("DS") && !lump.name.starts_with("D_")
}

fn one_doom_map(path: &Path, bytes: &[u8], picked: usize) -> Vec<u8> {
    let all = lumps(bytes);
    let starts = map_starts(&all);
    let is_part = |l: &Lump<'_>| MAP_PARTS.contains(&l.name.as_str());
    let has = |name: &str| all.iter().any(|l| l.name == name);
    // A map made by a player uses the pictures of the game itself.
    let mut games = Vec::new();
    if !(has("PLAYPAL") && has("TEXTURE1") && has("PNAMES")) {
        for other in neighbors(path, &["wad"]) {
            let Ok(bytes) = load(&other) else { continue };
            if bytes.starts_with(b"IWAD") || other.to_string_lossy().contains("free") {
                games.push(bytes);
            }
        }
    }
    let mut out: Vec<Lump<'_>> = Vec::new();
    for game in &games {
        let lumps = lumps(game);
        let starts = map_starts(&lumps);
        let rest = lumps.into_iter().enumerate();
        let rest = rest.filter(|(i, l)| !starts.contains(i) && !is_part(l) && is_picture(l));
        out.extend(rest.map(|(_, l)| l));
    }
    let rest = all.iter().enumerate();
    let rest = rest.filter(|(i, l)| !starts.contains(i) && !is_part(l) && is_picture(l));
    out.extend(rest.map(|(_, l)| l.clone()));
    let start = starts[picked];
    out.push(all[start].clone());
    out.extend(all[start + 1..].iter().take_while(|l| is_part(l)).cloned());
    write(&out)
}

fn is_look(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.ends_with(".art") || name == "palette.dat"
}

fn one_duke_map(path: &Path, bytes: &[u8], name: &str) -> Result<Vec<u8>, AssetError> {
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut map = bytes.to_vec();
    let mut groups = Vec::new();
    if is_group(bytes) {
        groups.push(bytes.to_vec());
    } else {
        for other in neighbors(path, &["grp"]) {
            groups.extend(load(&other).ok());
        }
    }
    for group in &groups {
        for (file, content) in group_files(group) {
            if is_look(&file) {
                files.push((file, content.to_vec()));
            } else if is_group(bytes)
                && stem(&file).eq_ignore_ascii_case(name)
                && is_duke_map(content)
            {
                map = content.to_vec();
            }
        }
    }
    for other in neighbors(path, &["art", "dat"]) {
        let file = other.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if is_look(file) {
            files.push((file.to_owned(), load(&other)?));
        }
    }
    files.push(("MAP.MAP".to_owned(), map));
    Ok(write_group(&files))
}
