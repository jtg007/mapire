//! Lets the build use cheaper materials on flat ground.
//!
//! The project keeps its materials, so ground that becomes a cliff later still looks right. Only
//! the map that goes to the compilers gets the simple version where nobody sees a difference.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{Face, Map, ground_faces_by_slope};
use omni_source::ProjectedGround;

use crate::assets::AssetCatalog;
use crate::atomic::atomic_write_bytes;
use crate::error::SessionError;

const STAGE_FOLDER: &str = "cheap_ground";

/// Material files the build needs and the number of terrain pieces that use them.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct CheapGround {
    pub pieces: usize,
    files: BTreeMap<String, String>,
}

/// `true` if the map has terrain with a material that is projected from three sides.
pub(crate) fn has_projected_ground(map: &Map, catalog: &AssetCatalog) -> bool {
    !catalog.projected_ground_in(map).is_empty()
}

/// Gives flat terrain of `map` the simple version of its material.
pub(crate) fn simplify_flat_ground(map: &mut Map, catalog: &AssetCatalog) -> CheapGround {
    let grounds = catalog.projected_ground_in(map);
    let flat = ground_faces_by_slope(map, |f| {
        let ground = grounds.get(&material_key(&f.material));
        ground.is_some_and(|g| g.obstacle().is_none())
    })
    .flat;
    let mut cheap = CheapGround::default();
    for (block, face) in flat {
        let face = &mut map.blocks[block].faces[face];
        let simple = grounds
            .get(&material_key(&face.material))
            .and_then(|g| g.flat(&face.u_axis, &face.v_axis));
        let Some(simple) = simple else { continue };
        face.material.clone_from(&simple.material);
        face.u_axis = simple.u_axis;
        face.v_axis = simple.v_axis;
        cheap.files.insert(simple.material, simple.vmt_text);
        cheap.pieces += 1;
    }
    cheap
}

impl CheapGround {
    /// Writes the material files below `compile_dir` and returns the folder the compilers and the
    /// packer have to search.
    pub(crate) fn write(&self, compile_dir: &Path) -> Result<Option<PathBuf>, SessionError> {
        if self.files.is_empty() {
            return Ok(None);
        }
        let root = compile_dir.join(STAGE_FOLDER);
        for (name, text) in &self.files {
            let mut path = root.join("materials");
            path.extend(name.split('/'));
            path.set_extension("vmt");
            if let Some(folder) = path.parent() {
                fs::create_dir_all(folder).map_err(|e| {
                    SessionError::io(format!("create material dir `{}`", folder.display()), e)
                })?;
            }
            atomic_write_bytes(&path, text.as_bytes())?;
        }
        Ok(Some(root))
    }

    /// Line for the build report, if anything was simplified.
    pub(crate) fn report(&self) -> Option<String> {
        (self.pieces > 0).then(|| {
            format!(
                "{} flat terrain pieces use a cheaper version of their material (same look, more frames per second)",
                self.pieces
            )
        })
    }
}

pub(crate) fn material_key(material: &str) -> String {
    let key = material.trim().replace('\\', "/").to_ascii_lowercase();
    key.trim_start_matches('/').to_owned()
}

fn terrain_materials(map: &Map) -> impl Iterator<Item = &Face> {
    let faces = map.blocks.iter().flat_map(|b| &b.faces);
    faces.filter(|f| f.displacement.is_some())
}

impl AssetCatalog {
    /// Terrain materials of `map` that are projected from three sides, read from their files.
    pub(crate) fn projected_ground_in(&self, map: &Map) -> BTreeMap<String, ProjectedGround> {
        let mut names: Vec<String> = Vec::new();
        for face in terrain_materials(map) {
            // Neighbouring pieces mostly share their material.
            if names.last().is_none_or(|n| *n != face.material) {
                names.push(face.material.clone());
            }
        }
        names.sort_unstable();
        names.dedup();
        let Ok(library) = self.materials.read() else {
            return BTreeMap::new();
        };
        let Some(library) = library.as_ref() else {
            return BTreeMap::new();
        };
        names
            .iter()
            .filter_map(|n| Some((material_key(n), library.projected_ground(&material_key(n))?)))
            .collect()
    }

    /// What the map check needs to know about these materials.
    pub(crate) fn projected_ground_notes(&self, map: &Map) -> BTreeMap<String, Option<String>> {
        self.projected_ground_in(map)
            .into_iter()
            .map(|(name, g)| (name, g.obstacle().map(str::to_owned)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::DVec3;
    use omni_checks::{CheckConfig, Severity, run_all_checks_with_context};
    use omni_map::{Block, DisplacementGrid};

    use super::*;

    /// A row of terrain tiles; the last two rise steeply.
    fn landscape(material: &str) -> Map {
        let mut map = Map::default();
        for i in 0..20 {
            let min = DVec3::new(f64::from(i) * 256.0, 0.0, -64.0);
            let max = min + DVec3::new(256.0, 256.0, 64.0);
            let mut block = Block::from_aabb(format!("t{i}"), min, max, material).expect("tile");
            let rise = if i < 18 { 32.0 } else { 512.0 };
            let heights: Vec<f64> = (0..25).map(|v| rise * f64::from(v % 5) / 4.0).collect();
            let start = [min.x, min.y, 0.0];
            let grid = DisplacementGrid::from_height_grid(2, start, 0.0, &heights, &[0.0; 25]);
            let top = block.faces.iter_mut().find(|f| f.plane.normal.z > 0.9);
            top.expect("top").displacement = Some(Arc::new(grid.expect("grid")));
            map.blocks.push(block);
        }
        map
    }

    fn put(root: &Path, file: &str, bytes: &[u8]) {
        let path = root.join("materials").join("cheap_test").join(file);
        fs::create_dir_all(path.parent().expect("folder")).expect("create");
        fs::write(path, bytes).expect("write");
    }

    #[test]
    fn the_build_simplifies_flat_ground_and_the_check_tells_about_it() {
        let dir = std::env::temp_dir().join(format!("omni_cheap_{}", std::process::id()));
        let vmt = "WorldVertexTransition\n{\n$basetexture cheap_test/snow\n$seamless_scale 0.001\n";
        put(&dir, "snow.vmt", format!("{vmt}}}\n").as_bytes());
        put(
            &dir,
            "grain.vmt",
            format!("{vmt}$detail cheap_test/snow\n}}\n").as_bytes(),
        );
        put(
            &dir,
            "plain.vmt",
            b"WorldVertexTransition\n{\n$basetexture cheap_test/snow\n}\n",
        );
        let mut vtf = vec![0u8; 80];
        vtf[16..20].copy_from_slice(&[0, 4, 0, 4]); // 1024 x 1024
        put(&dir, "snow.vtf", &vtf);
        let catalog = AssetCatalog::discover();
        catalog.set_project_custom_asset_root(Some(dir.clone()));

        let mut map = landscape("cheap_test/snow");
        let before = map.clone();
        let cheap = simplify_flat_ground(&mut map, &catalog);
        assert_eq!((cheap.pieces, cheap.files.len()), (18, 1));
        let changed = |i: usize| map.blocks[i] != before.blocks[i];
        assert!((0..18).all(changed) && !changed(18) && !changed(19));
        let root = cheap.write(&dir).expect("write").expect("folder");
        let face = map.blocks[0]
            .faces
            .iter()
            .find(|f| f.displacement.is_some());
        let file = format!("materials/{}.vmt", face.expect("terrain").material);
        let text = fs::read_to_string(root.join(file)).expect("material file");
        assert!(text.contains("cheap_test/snow") && !text.contains("$seamless_scale"));

        let severity = |material: &str| -> Vec<Severity> {
            let map = landscape(material);
            let ctx = catalog.build_check_context_for_map(&map);
            let live = catalog.build_cached_check_context_for_map(&map).0;
            assert_eq!(ctx.projected_ground, live.projected_ground);
            run_all_checks_with_context(&map, &CheckConfig::default(), &ctx)
                .findings
                .iter()
                .filter(|f| f.code == "expensive_flat_ground")
                .map(|f| f.severity)
                .collect()
        };
        assert_eq!(severity("cheap_test/snow"), [Severity::Info]);
        assert_eq!(severity("CHEAP_TEST/GRAIN"), [Severity::Warning]);
        assert!(severity("cheap_test/plain").is_empty());
        fs::remove_dir_all(&dir).expect("clean up");
    }
}
