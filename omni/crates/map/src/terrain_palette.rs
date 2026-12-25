//! Ground materials of the procedural landscapes.
//!
//! Every landscape uses one ground texture and blends rock, tracks, sand or snow over it. All
//! materials of a landscape share the same ground at alpha 0, so neighbouring tiles with different
//! materials never show a seam. The materials reference textures that ship with Empires and are
//! projected from three sides (`$seamless_scale`), so steep cliffs do not stretch. They have no
//! automatic grass and no `$bumpmap` (Source draws tangent space bump maps wrongly together with
//! `$seamless_scale`).

/// Folder of all built-in ground materials.
pub const TERRAIN_MATERIAL_FOLDER: &str = "omni/terrain/";

/// What a ground material shows at alpha 255.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerrainLayer {
    Rock,
    Path,
    Sand,
    /// Rock over snow: ground and rock of the high peaks.
    Snow,
}

/// One built-in ground material. A change of its content needs a new `_vN` name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainMaterial {
    pub name: &'static str,
    pub layer: TerrainLayer,
    /// `$basetexture`, visible at alpha 0.
    pub ground: &'static str,
    /// `$basetexture2`, visible at alpha 255.
    pub cover: &'static str,
    pub ground_surface: &'static str,
    pub cover_surface: &'static str,
    /// Average sRGB colors of both layers for pictures without textures.
    pub ground_rgb: [u8; 3],
    pub cover_rgb: [u8; 3],
}

const REPEAT_SCALE: &str = "0.001";

const HILL_GRASS: &str = "johnshandy/world/isle_hilltopgrass01";
const HILL_GRASS_RGB: [u8; 3] = [92, 102, 32];
const DIRT: &str = "maps/emp_chain/silk_ground2db";
const DIRT_RGB: [u8; 3] = [126, 104, 76];

macro_rules! ground {
    ($name:literal, $layer:ident, $ground:expr, $ground_surface:literal, $ground_rgb:expr,
     $cover:expr, $cover_surface:literal, $cover_rgb:expr) => {
        TerrainMaterial {
            name: concat!("omni/terrain/", $name),
            layer: TerrainLayer::$layer,
            ground: $ground,
            cover: $cover,
            ground_surface: $ground_surface,
            cover_surface: $cover_surface,
            ground_rgb: $ground_rgb,
            cover_rgb: $cover_rgb,
        }
    };
}

/// All built-in ground materials.
#[rustfmt::skip]
pub const TERRAIN_MATERIALS: &[TerrainMaterial] = &[
    ground!("canyon_rock_v1", Rock, HILL_GRASS, "grass", HILL_GRASS_RGB,
        "generic/l04/l04_cliff_a01", "rock", [112, 95, 80]),
    ground!("canyon_path_v1", Path, HILL_GRASS, "grass", HILL_GRASS_RGB, DIRT, "dirt", DIRT_RGB),
    ground!("coast_rock_v1", Rock, HILL_GRASS, "grass", HILL_GRASS_RGB,
        "johnshandy/world/keefrock07", "rock", [114, 122, 118]),
    ground!("coast_path_v1", Path, HILL_GRASS, "grass", HILL_GRASS_RGB, DIRT, "dirt", DIRT_RGB),
    ground!("coast_sand_v1", Sand, HILL_GRASS, "grass", HILL_GRASS_RGB,
        "johnshandy/world/keefsand01", "sand", [206, 180, 140]),
    ground!("islands_rock_v1", Rock, "silk/silk_grass_08d", "grass", [92, 90, 30],
        "silk/silk_rock_04c", "rock", [78, 78, 72]),
    ground!("islands_sand_v1", Sand, "silk/silk_grass_08d", "grass", [92, 90, 30],
        "johnshandy/world/keefsand01", "sand", [206, 180, 140]),
    ground!("highlands_rock_v1", Rock, "hourpitores/grass1", "grass", [82, 84, 43],
        "silk/silk_rock_05b", "rock", [84, 82, 70]),
    ground!("highlands_path_v1", Path, "hourpitores/grass1", "grass", [82, 84, 43],
        DIRT, "dirt", DIRT_RGB),
    ground!("mesa_rock_v1", Rock, "nature/ground/ground_dirt_pebbles", "dirt", [178, 128, 84],
        "hourpitores/rock1", "rock", [84, 75, 62]),
    ground!("mesa_path_v1", Path, "nature/ground/ground_dirt_pebbles", "dirt", [178, 128, 84],
        "silk/arid_crackedearth2", "dirt", [178, 156, 118]),
    ground!("alpine_rock_v1", Rock, "common/nature/grassfloor08", "grass", [76, 89, 60],
        "maps/emp_chain/silk_rock9bb", "rock", [86, 82, 74]),
    ground!("alpine_path_v1", Path, "common/nature/grassfloor08", "grass", [76, 89, 60],
        DIRT, "dirt", DIRT_RGB),
    ground!("alpine_snow_v1", Snow, "maps/emp_chain/silk_snow1a", "snow", [206, 214, 226],
        "maps/emp_chain/silk_rock9bb", "rock", [86, 82, 74]),
];

impl TerrainMaterial {
    /// Content of the material file (`materials/<name>.vmt`).
    pub fn vmt_text(&self) -> String {
        format!(
            "\"WorldVertexTransition\"\n{{\n\t\"$basetexture\" \"{}\"\n\t\"$basetexture2\" \"{}\"\n\
             \t\"$seamless_scale\" \"{REPEAT_SCALE}\"\n\t\"$surfaceprop\" \"{}\"\n\
             \t\"$surfaceprop2\" \"{}\"\n\t\"%tooltexture\" \"{}\"\n\t\"%keywords\" \"empires\"\n}}\n",
            self.ground, self.cover, self.ground_surface, self.cover_surface, self.cover
        )
    }
}

/// Finds a built-in ground material by name (any case, any slashes).
pub fn terrain_material(name: &str) -> Option<&'static TerrainMaterial> {
    let key = name
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    let key = key.strip_prefix("materials/").unwrap_or(&key);
    let key = key.strip_suffix(".vmt").unwrap_or(key);
    if !key.starts_with(TERRAIN_MATERIAL_FOLDER) {
        return None;
    }
    TERRAIN_MATERIALS.iter().find(|m| m.name == key)
}

/// Built-in ground materials used anywhere in `map`, in a fixed order.
pub fn terrain_materials_in(map: &crate::Map) -> Vec<&'static TerrainMaterial> {
    let mut found = vec![false; TERRAIN_MATERIALS.len()];
    for face in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
        .flat_map(|b| &b.faces)
    {
        if let Some(m) = terrain_material(&face.material)
            && let Some(i) = TERRAIN_MATERIALS.iter().position(|t| t.name == m.name)
        {
            found[i] = true;
        }
    }
    TERRAIN_MATERIALS
        .iter()
        .zip(found)
        .filter_map(|(m, used)| used.then_some(m))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_versioned_short_and_found_in_any_spelling() {
        for m in TERRAIN_MATERIALS {
            // VBSP adds `maps/<map>/<name>_wvt_patch` and stops at 128 characters.
            assert!(m.name.len() <= 40, "{}", m.name);
            assert!(m.name.contains("_v"), "{}", m.name);
            let shout = format!("materials\\{}.vmt", m.name.replace('/', "\\")).to_uppercase();
            assert_eq!(terrain_material(&shout), Some(m));
            let text = m.vmt_text();
            assert!(text.contains("$seamless_scale") && !text.contains("$bumpmap"));
        }
        assert!(terrain_material("nature/blendrockgrass004a").is_none());
    }
}
