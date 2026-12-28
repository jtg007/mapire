//! Finds the map in the file somebody wants to bring back: a `.bsp`, a workshop file of Garry's
//! Mod, or a file of Doom or Duke Nukem 3D with many maps.

use std::path::{Path, PathBuf};

use omni_source::{addon_folder, is_old_package, maps_in_package, unpack_gma, unpack_old_map};

const UNPACKED: &str = ".addon";

/// The map to rescue and what lies next to it.
pub(crate) struct SourceFile {
    pub bsp: PathBuf,
    pub addon: Option<PathBuf>,
    pub notes: Vec<String>,
    /// The other maps of the same file, each as `file#name`.
    pub other_maps: Vec<PathBuf>,
    /// Goes away again when the map is restored.
    unpacked: Option<PathBuf>,
}

impl Drop for SourceFile {
    fn drop(&mut self) {
        if let Some(folder) = &self.unpacked {
            let _ = std::fs::remove_dir_all(folder);
        }
    }
}

/// `doom2.wad#MAP07` means the map `MAP07` in `doom2.wad`.
pub(crate) fn split_map_name(path: &Path) -> (&Path, Option<&str>) {
    match path.to_str().and_then(|p| p.rsplit_once('#')) {
        Some((file, name)) if !path.exists() && !name.is_empty() => (Path::new(file), Some(name)),
        _ => (path, None),
    }
}

fn stem_of(path: &Path) -> &str {
    path.file_stem().and_then(|s| s.to_str()).unwrap_or("map")
}

/// Takes a `.bsp` as it is and unpacks files with maps in them into the new project.
pub(crate) fn open_source_file(path: &Path, project_dir: &Path) -> Result<SourceFile, String> {
    let (path, wanted) = split_map_name(path);
    let is_gma = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gma"));
    if !is_gma && !is_old_package(path) {
        return Ok(SourceFile {
            bsp: path.to_path_buf(),
            addon: addon_folder(path),
            notes: Vec::new(),
            other_maps: Vec::new(),
            unpacked: None,
        });
    }
    let folder = project_dir.join(UNPACKED);
    let found = if is_gma {
        from_addon(path, wanted, &folder)
    } else {
        let fail = |e| format!("`{}` cannot be opened: {e}", path.display());
        let names = maps_in_package(path).map_err(fail)?;
        let map = unpack_old_map(path, wanted, &folder);
        map.map(|map| (map, names)).map_err(fail)
    };
    let (bsp, names) = found.inspect_err(|_| {
        let _ = std::fs::remove_dir_all(&folder);
        // Only goes away if it is empty.
        let _ = std::fs::remove_dir(project_dir);
    })?;
    let taken = wanted.map_or_else(|| names.first().cloned().unwrap_or_default(), str::to_owned);
    let mut notes = Vec::new();
    if names.len() > 1 {
        let count = names.len();
        notes.push(format!(
            "{count} maps are in the file; {taken} is taken. For another one add its name, such as `{}#{}`.",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
            names.last().map_or("", String::as_str),
        ));
    }
    let others = names.iter().filter(|n| !n.eq_ignore_ascii_case(&taken));
    let other_maps = others.map(|n| PathBuf::from(format!("{}#{n}", path.display())));
    Ok(SourceFile {
        addon: is_gma.then(|| addon_folder(&bsp)).flatten(),
        bsp,
        notes,
        other_maps: other_maps.collect(),
        unpacked: Some(folder),
    })
}

/// The wanted or the largest map of a workshop file, and the names of all of them.
fn from_addon(
    path: &Path,
    wanted: Option<&str>,
    folder: &Path,
) -> Result<(PathBuf, Vec<String>), String> {
    let maps = unpack_gma(path, folder)
        .map_err(|e| format!("`{}` cannot be unpacked: {e}", path.display()))?;
    let names: Vec<String> = maps.iter().map(|m| stem_of(m).to_owned()).collect();
    let picked = match wanted {
        Some(wanted) => names.iter().position(|n| n.eq_ignore_ascii_case(wanted)),
        None => Some(0),
    };
    let map = picked.and_then(|i| maps.get(i)).cloned();
    let map = map.ok_or_else(|| match wanted {
        Some(wanted) if !names.is_empty() => format!(
            "there is no map `{wanted}` in `{}`; it has {}",
            path.display(),
            names.join(", ")
        ),
        _ => format!("there is no map in `{}`", path.display()),
    })?;
    Ok((map, names))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::split_map_name;

    #[test]
    fn a_map_in_a_file_is_named_after_the_file() {
        let split = |p| {
            let (file, name) = split_map_name(Path::new(p));
            (file.to_str().map(str::to_owned), name.map(str::to_owned))
        };
        let both = |a: &str, b: &str| (Some(a.to_owned()), Some(b.to_owned()));
        assert_eq!(
            split("maps/doom2.wad#MAP07"),
            both("maps/doom2.wad", "MAP07")
        );
        assert_eq!(split("old.bsp"), (Some("old.bsp".to_owned()), None));
        assert_eq!(split("old.wad#"), (Some("old.wad#".to_owned()), None));
    }
}
