//! What the two layers of the terrain blend materials shipped with Empires show, and how much
//! automatic grass (`%detailtype`) VBSP grows on them.
//!
//! Read from the material and `detail.vbsp` files of Empires in search path order. Alpha `0` shows
//! `$basetexture`, alpha `255` shows `$basetexture2`.

/// Order of the two layers of a blend material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendLayers {
    /// Alpha 0 is flat ground, alpha 255 is rock or road (most materials).
    #[default]
    GroundThenRock,
    /// Alpha 0 is rock, alpha 255 is flat ground.
    RockThenGround,
    /// Alpha 0 is beach sand, alpha 255 is grass.
    SandThenGrass,
}

fn material_key(material: &str) -> String {
    material
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

/// Returns the layer order of `material`; unknown materials use [`BlendLayers::GroundThenRock`].
pub fn blend_layers(material: &str) -> BlendLayers {
    match material_key(material).as_str() {
        "nature/blendrockgrass004a"
        | "nature/terrain/blend_grass1_rock1"
        | "nature/blendcliffdirt001a"
        | "nature/blendcliffgrass001a"
        | "nature/blendrockdirt002a"
        | "nature/blendrockdirt006a"
        | "nature/blendrockdirt007d"
        | "nature/blendrockgravel001a"
        | "nature/blendrocksand004a"
        | "nature/blendrocksand005a"
        | "common/nature/blend_grassfloor08_rockwall02" => BlendLayers::RockThenGround,
        "nature/blendsandgrass008a" => BlendLayers::SandThenGrass,
        _ => BlendLayers::GroundThenRock,
    }
}

/// Detail sprites VBSP places per million square HU on `material`, or `None` for materials that
/// do not ship with the game. VBSP aborts above 65,535 sprites per map.
pub fn detail_sprites_per_mhu2(material: &str) -> Option<f64> {
    if crate::terrain_palette::terrain_material(material).is_some() {
        return Some(0.0);
    }
    Some(match material_key(material).as_str() {
        "nature/blendrockgrass004a"
        | "nature/blendrocksand008d"
        | "nature/blendsandgrass008a"
        | "nature/blenddirtgrass008a"
        | "nature/blenddirtgrass008b"
        | "nature/terrain/blend_grass1_rock1"
        | "nature/terrain/blend_grass1_dirt1"
        | "nature/terrain/blend_grass1_dirt2"
        | "nature/blend_colorado_cliff_dirt_pebbles"
        | "nature/blendgrassdirt001a"
        | "nature/blendgrassgrass001a"
        | "nature/blendsandrock004a"
        | "nature/blendsandsand008b" => 0.0,
        "common/terrain/blend_red2_red3"
        | "common/terrain/blend_red2_red4"
        | "common/terrain/blend_red3_red4"
        | "maps/emp_mvalley/blenddirtdirt" => 5.0,
        "common/terrain/blend_grass01c_sand01a" | "common/terrain/blend_grass01c_sand01b" => 80.0,
        "nature/blenddirtgrass005a"
        | "nature/blenddirtgrass006a"
        | "nature/blendgrassgravel001b"
        | "nature/blendsandsand008a" => 300.0,
        "common/nature/blend_grass_mountainwall_000"
        | "common/nature/blend_grass_mud_003"
        | "common/nature/blend_grass_sandfloor009a_000"
        | "common/nature/blend_grassfloor08_rockwall02"
        | "nature/blenddirtgrass001b"
        | "nature/blendgrassgravel001a"
        | "nature/blendgrassgravel002a"
        | "nature/blendmuddirt001a" => 600.0,
        "nature/red_grass_thin" => 700.0,
        "nature/blendsandrock004c" | "nature/canal_reeds" => 750.0,
        "nature/red_grass" | "nature/rocks_red_grass" | "nature/short_red_grass" => 2000.0,
        "nature/blenddirtdirt001a" => 3000.0,
        _ => return None,
    })
}
