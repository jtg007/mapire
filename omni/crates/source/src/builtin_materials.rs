//! Puts the built-in ground materials where VBSP and the game can find them.
//!
//! The materials are part of the editor, not of the game. Before compiling, the ones a map uses
//! are written to `<game>/materials/omni/terrain/`; afterwards they are packed into the BSP, so
//! other players need nothing extra.

use std::path::Path;

use omni_map::{TERRAIN_MATERIAL_FOLDER, TERRAIN_MATERIALS};

use crate::bsp_autopak_scan::atomic_write_bytes;

/// Writes the built-in materials used by `vmf_path` into the game folder. Files that are already
/// up to date stay untouched. Returns the number of written files.
pub fn install_builtin_materials(vmf_path: &Path, game_dir: &Path) -> Result<usize, String> {
    let text = std::fs::read(vmf_path)
        .map_err(|err| format!("cannot read `{}`: {err}", vmf_path.display()))?;
    let text = String::from_utf8_lossy(&text).to_ascii_lowercase();
    if !text.contains(TERRAIN_MATERIAL_FOLDER) {
        return Ok(0);
    }
    let mut written = 0;
    for material in TERRAIN_MATERIALS {
        if !text.contains(&format!("\"{}\"", material.name)) {
            continue;
        }
        let mut target = game_dir.join("materials");
        target.extend(material.name.split('/'));
        target.set_extension("vmt");
        let content = material.vmt_text();
        if std::fs::read(&target).is_ok_and(|old| old == content.as_bytes()) {
            continue;
        }
        if let Some(folder) = target.parent() {
            std::fs::create_dir_all(folder)
                .map_err(|err| format!("cannot create `{}`: {err}", folder.display()))?;
        }
        atomic_write_bytes(&target, content.as_bytes())
            .map_err(|err| format!("cannot write `{}`: {err}", target.display()))?;
        written += 1;
    }
    Ok(written)
}

/// Content of `materials/<name>.vmt` for a built-in ground material.
pub(crate) fn builtin_material_file(rel: &str) -> Option<Vec<u8>> {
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
