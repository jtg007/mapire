//! Finds stand-ins for textures and models of another game among those Empires has.

use std::collections::BTreeMap;

use omni_map::Map;
use omni_source::{BspMaterialLook, MaterialLibrary};

use crate::assets::AssetCatalog;
use crate::rescue_grass::value_of;

/// What a texture shows, by words in its name. The first line that fits counts.
const KINDS: &[(&str, &[&str])] = &[
    ("water", &["water", "slime"]),
    ("glass", &["glass", "window", "wndw", "wndow"]),
    ("grate", &["grate", "fence", "chain", "wire", "railing"]),
    ("door", &["door"]),
    ("brick", &["brick"]),
    ("tile", &["tile", "marble"]),
    ("roof", &["roof", "shingle"]),
    ("crate", &["crate", "pallet"]),
    ("wood", &["wood", "plank", "parquet", "timber"]),
    (
        "metal",
        &[
            "metal",
            "steel",
            "iron",
            "ibeam",
            "girder",
            "floorplate",
            "corrugated",
            "duct",
        ],
    ),
    ("road", &["asphalt", "road", "pavement", "street", "tarmac"]),
    ("grass", &["grass", "lawn", "hedge", "leaves", "moss"]),
    ("snow", &["snow", "ice0", "frost"]),
    (
        "sand",
        &["sand", "dirt", "ground", "gravel", "mud", "soil", "desert"],
    ),
    ("rock", &["rock", "cliff", "stone", "cobble", "boulder"]),
    (
        "plaster",
        &["plaster", "stucco", "residwall", "wallpaper", "resid"],
    ),
    ("carpet", &["carpet", "cloth", "fabric"]),
    ("concrete", &["concrete", "cement", "bunker"]),
];
const SEE_THROUGH: &[&str] = &["water", "glass", "grate"];
/// Kinds that suit any wall, floor or ceiling when the name says nothing.
const PLAIN: &[&str] = &[
    "concrete", "plaster", "metal", "wood", "tile", "brick", "sand", "rock",
];
const NOT_FOR_WALLS: &[&str] = &[
    "dev/",
    "tools/",
    "editor/",
    "decals/",
    "overlays/",
    "signs/",
    "models/",
    "omni_",
    "maps/",
    "effects/",
    "sprites/",
    "engine/",
    "lights/",
    "vgui/",
    "particle",
];
const MOST_CANDIDATES: usize = 500;

/// Stand-ins for models, by words in the name of the missing one.
const MODEL_STAND_INS: &[(&[&str], &str)] = &[
    (
        &["bush", "shrub", "hedge"],
        "models/common/props_foliage/shrubs/bigbush2a.mdl",
    ),
    (
        &["fern", "plant"],
        "models/common/props_foliage/lake/ferna.mdl",
    ),
    (
        &["pine", "spruce", "fir_", "evergreen"],
        "models/custom/rappe/props_foliage/trees/rappe_pine02.mdl",
    ),
    (
        &["tree"],
        "models/common/props_foliage/trees/lighttree04d.mdl",
    ),
    (
        &["rock", "boulder"],
        "models/common/props_foliage/lake/rockmedium_vara.mdl",
    ),
    (&["pallet"], "models/props_junk/wood_pallet001a.mdl"),
    (
        &["crate", "cardboard_box"],
        "models/props_junk/wood_crate001a.mdl",
    ),
    (
        &["barrel", "oildrum", "drum"],
        "models/props_c17/oildrum001.mdl",
    ),
    (
        &["vending"],
        "models/props_interiors/vendingmachinesoda01a.mdl",
    ),
    (
        &["dumpster", "trashcan"],
        "models/props_junk/trashdumpster01a.mdl",
    ),
    (&["bench"], "models/props_c17/bench01a.mdl"),
    (&["chair"], "models/props_c17/furniturechair001a.mdl"),
    (
        &["table", "desk"],
        "models/props_c17/furnituretable001a.mdl",
    ),
];
/// Parts of the models above that only look right on the whole one.
const NO_STAND_IN: &[&str] = &["skybox", "card", "gib", "light", "lamp", "cluster", "chunk"];

struct Candidate {
    name: String,
    look: BspMaterialLook,
}

/// Looks for stand-ins and remembers what it has read.
pub(crate) struct StandIns<'a> {
    library: &'a MaterialLibrary,
    by_kind: BTreeMap<(&'static str, bool), Vec<Candidate>>,
}

pub(crate) fn kind_of(material: &str) -> &'static str {
    let name = material.to_ascii_lowercase();
    let fitting = KINDS
        .iter()
        .find(|(_, words)| words.iter().any(|w| name.contains(w)));
    fitting.map_or("", |(kind, _)| kind)
}

impl<'a> StandIns<'a> {
    pub(crate) fn new(library: &'a MaterialLibrary) -> Self {
        Self {
            library,
            by_kind: BTreeMap::new(),
        }
    }

    /// The material that looks most like `missing`, and the size of its picture.
    /// `terrain` asks for one that mixes two textures.
    pub(crate) fn find(
        &mut self,
        missing: &str,
        look: BspMaterialLook,
        terrain: bool,
    ) -> Option<(String, [u32; 2])> {
        let low = missing.to_ascii_lowercase();
        if let Some(tool) = low.rsplit('/').next().filter(|n| n.starts_with("tools")) {
            let name = match tool {
                t if t.starts_with("toolsblockbullets") => "TOOLS/TOOLSBLOCKBULLETS",
                t if t.starts_with("toolsblack") => "TOOLS/TOOLSBLACK",
                _ => "TOOLS/TOOLSNODRAW",
            };
            return Some((name.to_owned(), [0, 0]));
        }
        let kind = kind_of(&low);
        let kinds: Vec<&'static str> = match kind {
            _ if terrain => vec![kind, ""],
            "" => PLAIN.to_vec(),
            kind => vec![kind],
        };
        let mut best: Option<(f64, String, [u32; 2])> = None;
        for kind in kinds {
            if !self.by_kind.contains_key(&(kind, terrain)) {
                let found = self.read_candidates(kind, terrain);
                self.by_kind.insert((kind, terrain), found);
            }
            for candidate in &self.by_kind[&(kind, terrain)] {
                let off = difference(&low, look, candidate);
                if best.as_ref().is_none_or(|(least, ..)| off < *least) {
                    best = Some((off, candidate.name.clone(), candidate.look.size));
                }
            }
        }
        best.map(|(_, name, size)| (name, size))
    }

    fn read_candidates(&self, kind: &'static str, terrain: bool) -> Vec<Candidate> {
        let fitting = self.library.all_materials().iter().filter(|name| {
            let low = name.to_ascii_lowercase();
            let any = terrain && kind.is_empty();
            low.contains("blend") == terrain
                && (any || kind_of(&low) == kind)
                && !NOT_FOR_WALLS.iter().any(|start| low.starts_with(start))
                && !["skybox", "decal", "overlay"]
                    .iter()
                    .any(|word| low.contains(word))
        });
        let read = fitting.filter_map(|name| self.read_candidate(name, kind, terrain));
        read.take(MOST_CANDIDATES).collect()
    }

    fn read_candidate(&self, name: &str, kind: &str, terrain: bool) -> Option<Candidate> {
        let text = self.library.read_vmt(name).ok()?;
        let shader = text
            .trim_start()
            .trim_start_matches('"')
            .to_ascii_lowercase();
        let suits = match kind {
            _ if terrain => shader.starts_with("worldvertextransition"),
            "water" => shader.starts_with("water"),
            _ => shader.starts_with("lightmappedgeneric"),
        };
        let set = |key: &str| value_of(&text, key).is_some_and(|v| v != "0");
        let see_through = set("$translucent") || set("$alphatest");
        if !suits || (kind != "water" && see_through != SEE_THROUGH.contains(&kind) && !terrain) {
            return None;
        }
        let look = if kind == "water" {
            BspMaterialLook::default()
        } else {
            let texture = value_of(&text, "$basetexture")?.replace('\\', "/");
            look_of_texture(self.library, &texture)?
        };
        Some(Candidate {
            name: name.to_owned(),
            look,
        })
    }
}

/// Reads color and size from the head of a texture file.
pub(crate) fn look_of_texture(library: &MaterialLibrary, texture: &str) -> Option<BspMaterialLook> {
    let texture = texture.trim_end_matches(".vtf").to_ascii_lowercase();
    let file = format!("materials/{texture}.vtf");
    let bytes = library.read_asset_bytes(&file).ok()?;
    let head = bytes.get(..44).filter(|h| h.starts_with(b"VTF\0"))?;
    let size = |at: usize| u32::from(u16::from_le_bytes([head[at], head[at + 1]]));
    let part = |at: usize| f32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    Some(BspMaterialLook {
        color: [part(32), part(36), part(40)],
        size: [size(16), size(18)],
    })
}

/// How different two materials look. A gap of 1 is that between black and white in one color.
fn difference(missing: &str, look: BspMaterialLook, candidate: &Candidate) -> f64 {
    let shown = |c: f32| f64::from(c.clamp(0.0, 1.0)).sqrt();
    let colors = look.color.iter().zip(&candidate.look.color);
    let color: f64 = colors.map(|(a, b)| (shown(*a) - shown(*b)).powi(2)).sum();
    let name = candidate.name.to_ascii_lowercase();
    let words = |text: &str| -> Vec<String> {
        let parts = text.split(|c: char| !c.is_ascii_alphabetic());
        parts.filter(|w| w.len() > 3).map(str::to_owned).collect()
    };
    let own = words(missing);
    let shared = words(&name).iter().filter(|w| own.contains(w)).count();
    let file = |text: &str| text.rsplit('/').next().unwrap_or(text).to_owned();
    let same_file = if file(&name) == file(missing) {
        0.3
    } else {
        0.0
    };
    color.sqrt() - 0.04 * shared.min(3) as f64 - same_file
}

/// The model to show instead of `missing`.
pub(crate) fn model_stand_in(missing: &str) -> Option<&'static str> {
    let missing = missing.to_ascii_lowercase();
    if missing.contains("/skybox/") {
        // Tiny versions for the far view would become as large as real ones.
        return None;
    }
    let name = missing.rsplit('/').next()?;
    if NO_STAND_IN.iter().any(|word| name.contains(word)) {
        return None;
    }
    let mut all = MODEL_STAND_INS.iter();
    all.find(|(words, _)| words.iter().any(|w| name.contains(w)))
        .map(|(_, model)| *model)
}

/// Words in the names of skies and skies of the game that look like that.
const SKIES_BY_NAME: &[(&[&str], &[&str])] = &[
    (
        &["night", "nite", "space", "black", "star", "neb", "moon"],
        &["sky_borealis01", "sky_day03_06"],
    ),
    (
        &["dusk", "sunset", "even", "dawn", "red", "morning"],
        &["empsky_sunset1", "sky_day01_07"],
    ),
    (
        &["desert", "dust", "egypt", "sand"],
        &["empsky_day2", "sky_day02_01"],
    ),
    (
        &["blue", "clear", "tropic", "grass", "hill", "show"],
        &["empsky_day3_", "sky_day02_01"],
    ),
    (
        &["storm", "rain", "office", "snow", "cx", "train"],
        &["empsky_overcast2", "sky_day01_01"],
    ),
];

/// A sky the game has, bright or dark like the light of the map.
pub(crate) fn sky_stand_in(map: &Map, catalog: &AssetCatalog) -> Option<String> {
    let skies = catalog.list_skyboxes();
    let sun = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("light_environment"));
    let light = sun
        .and_then(|e| e.properties.get("_light"))
        .map_or("", String::as_str);
    let parts: Vec<f64> = light
        .split_whitespace()
        .filter_map(|v| v.parse().ok())
        .collect();
    let bright = match parts[..] {
        [r, g, b, strength, ..] => (r + g + b) / 765.0 * strength,
        _ => 200.0,
    };
    let wanted = map.world_properties.iter();
    let wanted = wanted.filter(|(k, _)| k.eq_ignore_ascii_case("skyname"));
    let wanted: String = wanted.map(|(_, v)| v.to_ascii_lowercase()).collect();
    let mut by_name = SKIES_BY_NAME.iter();
    let named = by_name.find(|(words, _)| words.iter().any(|w| wanted.contains(w)));
    let order: &[&str] = if let Some((_, skies)) = named {
        skies
    } else if bright < 60.0 {
        &["sky_borealis01", "sky_day03_06", "sky_day01_01"]
    } else {
        &["sky_day01_01", "sky_day02_01"]
    };
    let has = |name: &&&str| skies.iter().any(|s| s.eq_ignore_ascii_case(name));
    order.iter().find(has).map(|s| (*s).to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stand_ins_are_of_the_same_kind() {
        assert_eq!(
            kind_of("CS_ITALY/BRICKWALL01"),
            kind_of("brick/brickwall031d")
        );
        assert_ne!(kind_of("wood/plank01"), kind_of("brick/brickwall031d"));
        let barrel = model_stand_in("models/props_c17/csgo_barrel_blue.mdl");
        assert!(barrel.is_some_and(|m| m.contains("oildrum")), "{barrel:?}");
        assert_eq!(model_stand_in("models/props/skybox/barrel_far.mdl"), None);
        assert_eq!(model_stand_in("models/hats/unusual_thing.mdl"), None);
    }
}
