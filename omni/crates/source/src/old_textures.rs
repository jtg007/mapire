//! Textures of games before Source, written as `.vtf` and `.vmt` into the new project.

use std::collections::BTreeMap;

use crate::bsp_decompile::BspMaterialLook;
use crate::dxt5_write::{
    VTF_DXT5_FLAGS, encode_vtf_72_dxt1_mipmapped, encode_vtf_72_dxt5_mipmapped, nearest_pot_capped,
    resize_rgba8,
};

const FOLDER: &str = "oldgames";
/// Small pictures get twice the size, smoothed, so that they do not look like mush up close.
const SMALL: u32 = 256;
const LARGEST: u32 = 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Surface {
    Wall,
    /// Parts of the picture are holes, like in a fence.
    Holes,
    /// Glows by itself and flows; players swim in it.
    Liquid,
}

#[derive(Clone)]
pub(crate) struct Picture {
    pub size: [u32; 2],
    pub rgba: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct OldTextures {
    /// Path in the game folder and content.
    pub files: BTreeMap<String, Vec<u8>>,
    pub looks: BTreeMap<String, BspMaterialLook>,
    sizes: BTreeMap<String, [u32; 2]>,
}

/// Letters every file system takes.
pub(crate) fn file_name(name: &str) -> String {
    let plain = |c: char| {
        if c.is_ascii_alphanumeric() {
            c.to_ascii_lowercase()
        } else {
            '_'
        }
    };
    let name: String = name.trim().chars().map(plain).collect();
    if name.is_empty() {
        "unnamed".into()
    } else {
        name
    }
}

/// Fine structures of Empires and the words in names of textures they belong to.
const FINE_STRUCTURES: &[(&str, &[&str])] = &[
    (
        "detail/metal_detail_01",
        &[
            "metal", "steel", "iron", "pipe", "door", "grate", "duct", "tech", "lab",
        ],
    ),
    (
        "detail/wood_detail_01",
        &["wood", "crate", "plank", "box", "bark"],
    ),
    ("detail/detail_grass_01", &["grass", "lawn", "moss"]),
    ("detail/detail_snow_01", &["snow", "ice"]),
    ("detail/detail_sand_01", &["sand", "dust", "desert"]),
    (
        "detail/detail_dirt_01",
        &["dirt", "mud", "gravel", "ground"],
    ),
    ("detail/detail_rock_01", &["rock", "cliff", "stone", "cave"]),
    ("detail/detail_road_01", &["road", "street", "asph"]),
    (
        "detail/plaster_detail_01",
        &["plaster", "wall", "paint", "stucco"],
    ),
];
/// One picture of a fine structure covers this many units.
const FINE_STRUCTURE_HU: f64 = 32.0;

/// Old pictures are coarse; seen from close up a fine structure on top makes them sharp.
fn fine_structure(name: &str, width: u32) -> String {
    let name = name.to_ascii_lowercase();
    // Screens, signs and lamps are smooth.
    if name.starts_with('~')
        || ["sign", "screen", "light", "sky", "glass", "black"]
            .iter()
            .any(|w| name.contains(w))
    {
        return String::new();
    }
    let mut all = FINE_STRUCTURES.iter();
    let fitting = all.find(|(_, words)| words.iter().any(|w| name.contains(w)));
    let texture = fitting.map_or("detail/detail_concrete_03", |(texture, _)| *texture);
    let times = (f64::from(width) / FINE_STRUCTURE_HU).clamp(1.0, 16.0);
    format!(
        "\t\"$detail\" \"{texture}\"\n\t\"$detailscale\" \"{times}\"\n\t\"$detailblendfactor\" \"0.7\"\n\t\"$detailblendmode\" \"0\"\n"
    )
}

impl OldTextures {
    /// Adds a picture and returns the name of its material.
    pub(crate) fn add(
        &mut self,
        map: &str,
        name: &str,
        picture: &Picture,
        surface: Surface,
    ) -> Option<String> {
        let material = format!("{FOLDER}/{}/{}", file_name(map), file_name(name));
        if self.sizes.contains_key(&material) {
            return Some(material);
        }
        let grown = picture.size.map(|side| {
            let wanted = if side <= SMALL { side * 2 } else { side };
            nearest_pot_capped(wanted, LARGEST)
        });
        let [w, h] = picture.size;
        let rgba = resize_rgba8(w, h, &picture.rgba, grown[0], grown[1]).ok()?;
        let vtf = if surface == Surface::Holes {
            let [w, h] = grown;
            encode_vtf_72_dxt5_mipmapped(w, h, &rgba, VTF_DXT5_FLAGS, false, 16, false).ok()?
        } else {
            let rgb: Vec<u8> = rgba
                .chunks_exact(4)
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect();
            encode_vtf_72_dxt1_mipmapped(grown[0], grown[1], &rgb).ok()?
        };
        let extra = match surface {
            Surface::Wall => "",
            Surface::Holes => "\t\"$alphatest\" \"1\"\n\t\"$alphatestreference\" \"0.5\"\n",
            Surface::Liquid => {
                "\t\"%compilewater\" \"1\"\n\t\"$nocull\" \"1\"\n\t\"$surfaceprop\" \"water\"\n\t\"Proxies\"\n\t{\n\t\t\"TextureScroll\"\n\t\t{\n\t\t\t\"texturescrollvar\" \"$basetexturetransform\"\n\t\t\t\"texturescrollrate\" \"0.03\"\n\t\t\t\"texturescrollangle\" \"35\"\n\t\t}\n\t}\n"
            }
        };
        let detail = if surface == Surface::Wall {
            fine_structure(name, picture.size[0])
        } else {
            String::new()
        };
        let shader = if surface == Surface::Liquid {
            "UnlitGeneric"
        } else {
            "LightmappedGeneric"
        };
        let vmt =
            format!("\"{shader}\"\n{{\n\t\"$basetexture\" \"{material}\"\n{extra}{detail}}}\n");
        self.files.insert(format!("materials/{material}.vtf"), vtf);
        self.files
            .insert(format!("materials/{material}.vmt"), vmt.into_bytes());
        self.sizes.insert(material.clone(), grown);
        Some(material)
    }

    /// A variant of a material that lets light through, `alpha` from 0 to 1.
    pub(crate) fn see_through(&mut self, material: &str, alpha: f64) -> Option<String> {
        let percent = (alpha.clamp(0.05, 1.0) * 100.0).round();
        let variant = format!("{material}_a{percent}");
        let text = self.files.get(&format!("materials/{material}.vmt"))?;
        let text = String::from_utf8_lossy(text).into_owned();
        let extra = format!(
            "\t\"$translucent\" \"1\"\n\t\"$alpha\" \"{}\"\n}}\n",
            percent / 100.0
        );
        let text = text.strip_suffix("}\n")?.to_owned() + &extra;
        let size = *self.sizes.get(material)?;
        self.files
            .insert(format!("materials/{variant}.vmt"), text.into_bytes());
        self.sizes.insert(variant.clone(), size);
        Some(variant)
    }

    /// Names a texture nobody has; a similar one of Empires takes its place later.
    pub(crate) fn missing(&mut self, name: &str, size: [u32; 2]) -> String {
        let material = format!("{FOLDER}/{}", file_name(name));
        // Different ones get different stand-ins.
        let shade = name.bytes().map(u32::from).sum::<u32>() % 6;
        self.looks.insert(
            material.clone(),
            BspMaterialLook {
                color: [0.05 + 0.035 * shade as f32; 3],
                size,
            },
        );
        material
    }

    /// How many times larger the picture is now than in the old game.
    pub(crate) fn growth(&self, material: &str, old: [u32; 2]) -> [f64; 2] {
        let new = self.sizes.get(material).copied().unwrap_or(old);
        [0, 1].map(|i| f64::from(new[i]) / f64::from(old[i].max(1)))
    }
}
