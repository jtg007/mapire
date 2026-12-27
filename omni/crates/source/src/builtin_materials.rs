//! Puts the built-in ground materials where VBSP and the game can find them.
//!
//! The materials are part of the editor, not of the game. Before compiling, the ones a map uses
//! are written to `<game>/materials/omni/terrain/`; afterwards they are packed into the BSP, so
//! other players need nothing extra.

use std::path::Path;

use omni_map::{LABEL_MATERIAL, TERRAIN_MATERIAL_FOLDER, TERRAIN_MATERIALS};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::label_font::label_file;
use crate::weather_flakes::weather_flake_file;

/// Writes the built-in materials used by `vmf_path` into the game folder. Files that are already
/// up to date stay untouched. Returns the number of written files.
pub fn install_builtin_materials(vmf_path: &Path, game_dir: &Path) -> Result<usize, String> {
    let text = std::fs::read(vmf_path)
        .map_err(|err| format!("cannot read `{}`: {err}", vmf_path.display()))?;
    let text = String::from_utf8_lossy(&text).to_ascii_lowercase();
    let mut written = 0;
    if text.contains(LABEL_MATERIAL) {
        for ext in ["vmt", "vtf"] {
            let file = format!("materials/{LABEL_MATERIAL}.{ext}");
            let content = label_file(&file).ok_or_else(|| format!("cannot draw `{file}`"))?;
            written += usize::from(install(game_dir, &file, &content)?);
        }
    }
    if !text.contains(TERRAIN_MATERIAL_FOLDER) {
        return Ok(written);
    }
    for material in TERRAIN_MATERIALS {
        if !text.contains(&format!("\"{}\"", material.name)) {
            continue;
        }
        let file = format!("materials/{}.vmt", material.name);
        written += usize::from(install(game_dir, &file, material.vmt_text().as_bytes())?);
    }
    Ok(written)
}

/// Writes one file below the game folder; `false` when it is already up to date.
fn install(game_dir: &Path, rel: &str, content: &[u8]) -> Result<bool, String> {
    let mut target = game_dir.to_path_buf();
    target.extend(rel.split('/'));
    if std::fs::read(&target).is_ok_and(|old| old == content) {
        return Ok(false);
    }
    if let Some(folder) = target.parent() {
        std::fs::create_dir_all(folder)
            .map_err(|err| format!("cannot create `{}`: {err}", folder.display()))?;
    }
    atomic_write_bytes(&target, content)
        .map_err(|err| format!("cannot write `{}`: {err}", target.display()))?;
    Ok(true)
}

/// Content of a built-in file: `materials/<name>.vmt` of a ground material, a weather flake, or
/// the letters of labels.
pub(crate) fn builtin_material_file(rel: &str) -> Option<Vec<u8>> {
    if let Some(flake) = weather_flake_file(rel) {
        return Some(flake);
    }
    if let Some(label) = label_file(rel) {
        return Some(label);
    }
    let name = rel.strip_prefix("materials/")?.strip_suffix(".vmt")?;
    omni_map::terrain_material(name).map(|m| m.vmt_text().into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_used_materials_are_written_once() {
        let dir = std::env::temp_dir().join(format!("omni_builtin_mat_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let vmf = dir.join("map.vmf");
        std::fs::write(&vmf, "\"material\" \"OMNI/TERRAIN/CANYON_ROCK_V1\"").expect("vmf");
        assert_eq!(install_builtin_materials(&vmf, &dir), Ok(1));
        assert_eq!(
            install_builtin_materials(&vmf, &dir),
            Ok(0),
            "already up to date"
        );
        let file = dir.join("materials/omni/terrain/canyon_rock_v1.vmt");
        let text = std::fs::read(file).expect("material file");
        assert_eq!(
            Some(text),
            builtin_material_file("materials/omni/terrain/canyon_rock_v1.vmt")
        );
        std::fs::write(&vmf, "\"material\" \"brick/brickwall001a\"").expect("vmf");
        assert_eq!(install_builtin_materials(&vmf, &dir), Ok(0));
        std::fs::remove_dir_all(&dir).expect("clean up");
    }
}
