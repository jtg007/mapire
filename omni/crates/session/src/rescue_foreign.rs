//! Makes a map of another Source game playable in Empires.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use omni_map::{
    AssetKind, Block, Map, PhyModelHulls, UvAxis, format_origin, is_from_another_game,
    set_up_for_empires,
};
use omni_source::{BspMaterialLook, MaterialLibrary};

use crate::assets::AssetCatalog;
use crate::rescue_foreign_looks::{StandIns, look_of_texture, model_stand_in, sky_stand_in};
use crate::rescue_grass::value_of;

const NO_TEXTURE: &str = "TOOLS/TOOLSNODRAW";
const INVISIBLE_TERRAIN: &str = "tools/toolsinvisibledisplacement";

/// Sets the map up for Empires if it is from another game. Returns the new map and what was done.
pub(crate) fn fit_for_empires(
    map: &Map,
    catalog: &AssetCatalog,
    looks: &BTreeMap<String, BspMaterialLook>,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
    own_files: &Path,
    build_up: bool,
) -> Option<(Map, Vec<String>)> {
    if !is_from_another_game(map) {
        return None;
    }
    let mut map = map.clone();
    let mut notes = vec!["The map is from another game and is set up for Empires.".to_owned()];
    let all_known = catalog.knows_all_classes();
    let mut context = catalog.check_context().clone();
    context.model_phy_hulls.clone_from(phy_hulls);
    let knows = |class: &str| {
        !all_known || omni_checks::fgd_ghosts::game_knows_class(class, catalog.check_context())
    };
    let setup = set_up_for_empires(&mut map, &context, knows, build_up);
    if let Some(points) = setup.commander {
        notes.push(format!(
            "There is room for commanders: both teams have a base and {points} resource point(s)."
        ));
    } else if setup.starts.contains(&0) {
        notes.push("No place for the teams was found; add starts for both teams.".into());
    } else {
        let origin = if setup.own_team_starts {
            "Both teams start where the teams of the other game started"
        } else {
            "Both teams start at two places far away from each other"
        };
        notes.push(format!(
            "{origin}; {} flag(s) are on the way between.",
            setup.flags
        ));
    }
    if setup.cover > 0 {
        let count = setup.cover;
        notes.push(format!(
            "{count} object(s) give cover on open ground between the bases."
        ));
    }
    if setup.removed_objects > 0 {
        let count = setup.removed_objects;
        notes.push(format!(
            "{count} object(s) only the other game has are left out."
        ));
    }
    bring_invisible_terrain(&map, catalog, own_files);
    notes.extend(replace_missing_looks(&mut map, catalog, looks));
    let painted = paint_bare_models(&map, catalog, own_files);
    if painted > 0 {
        catalog.register_custom_asset_root(own_files.to_path_buf());
        notes.push(format!(
            "{painted} model(s) of the map came without a texture and got one."
        ));
    }
    Some((map, notes))
}

/// Terrain nobody sees but everybody bumps into has a material of its own in other games.
fn bring_invisible_terrain(map: &Map, catalog: &AssetCatalog, own_files: &Path) {
    let is_used = map
        .blocks
        .iter()
        .flat_map(|b| &b.faces)
        .any(|face| face.displacement.is_some() && clean(&face.material) == INVISIBLE_TERRAIN);
    if !is_used {
        return;
    }
    let folder = own_files.join("materials").join("tools");
    let text = "\"LightmappedGeneric\"\n{\n\t\"$basetexture\" \"tools/toolsinvisible\"\n\t\"$no_draw\" \"1\"\n\t\"$translucent\" \"1\"\n}\n";
    let file = folder.join("toolsinvisibledisplacement.vmt");
    if std::fs::create_dir_all(&folder)
        .and_then(|()| std::fs::write(file, text))
        .is_ok()
    {
        catalog.register_custom_asset_root(own_files.to_path_buf());
    }
}

/// Replaces textures, models and the sky that Empires does not have.
fn replace_missing_looks(
    map: &mut Map,
    catalog: &AssetCatalog,
    looks: &BTreeMap<String, BspMaterialLook>,
) -> Vec<String> {
    let missing = catalog.missing_assets(map, None);
    let of = |kind: AssetKind| -> BTreeSet<String> {
        let fitting = missing.iter().filter(|a| a.kind == kind);
        fitting.map(|a| a.name.clone()).collect()
    };
    let mut notes = Vec::new();
    if let Ok(guard) = catalog.materials.read()
        && let Some(library) = guard.as_ref()
    {
        let mut materials = of(AssetKind::Material);
        materials.extend(without_picture(map, library));
        let count = replace_materials(map, library, &materials, looks);
        if count > 0 {
            notes.push(format!(
                "{count} missing texture(s) are replaced by similar ones."
            ));
        }
        let gone = remove_pictures(map, &materials);
        if gone > 0 {
            notes.push(format!(
                "{gone} sign(s) or decal(s) without a texture are left out."
            ));
        }
    }
    let models = of(AssetKind::Model);
    let (replaced, removed) = replace_models(map, catalog, &models);
    if replaced > 0 {
        notes.push(format!(
            "{replaced} missing prop(s) are replaced by similar ones."
        ));
    }
    if removed > 0 {
        notes.push(format!(
            "{removed} prop(s) Empires does not have are left out."
        ));
    }
    let (sounds, scapes) = (of(AssetKind::Sound), of(AssetKind::Soundscape));
    let is_area = |e: &&omni_map::Entity| {
        let class = e.classname.to_ascii_lowercase();
        class == "env_soundscape"
            && prop(e, "soundscape").is_some_and(|s| !scapes.contains(&clean(s)))
    };
    let areas = map.entities.iter().filter(is_area);
    let areas: BTreeSet<String> = areas
        .filter_map(|e| Some(clean(prop(e, "targetname")?)))
        .collect();
    map.entities.retain(|e| {
        let class = e.classname.to_ascii_lowercase();
        let names = |key: &str, gone: &BTreeSet<String>| {
            let value = prop(e, key).map(|v| v.replace('\\', "/").to_ascii_lowercase());
            value.is_some_and(|v| gone.contains(v.trim_start_matches(|c| "*#@><^)}!?".contains(c))))
        };
        let silent = class == "ambient_generic" && names("message", &sounds);
        // It stands for a sound area of its own map, by the name of that object.
        let own_name = class == "env_soundscape_proxy"
            && prop(e, "MainSoundscapeName").is_some_and(|name| !areas.contains(&clean(name)));
        !(silent || own_name || class.starts_with("env_soundscape") && names("soundscape", &scapes))
    });
    let sky = prop_of_world(map, "skyname").unwrap_or_default();
    let skies = catalog.list_skyboxes();
    if !skies.is_empty()
        && !skies.iter().any(|s| s.eq_ignore_ascii_case(&sky))
        && let Some(new) = sky_stand_in(map, catalog)
    {
        map.world_properties
            .retain(|k, _| !k.eq_ignore_ascii_case("skyname"));
        map.world_properties.insert("skyname".to_owned(), new);
        notes.push("Empires does not have the sky of the map; it got a similar one.".into());
    }
    notes
}

fn prop<'a>(e: &'a omni_map::Entity, key: &str) -> Option<&'a str> {
    let mut all = e.properties.iter();
    let found = all.find(|(k, _)| k.eq_ignore_ascii_case(key));
    found.map(|(_, v)| v.trim())
}

fn prop_of_world(map: &Map, key: &str) -> Option<String> {
    let mut all = map.world_properties.iter();
    let found = all.find(|(k, _)| k.eq_ignore_ascii_case(key));
    found.map(|(_, v)| v.trim().to_owned())
}

fn clean(material: &str) -> String {
    material.replace('\\', "/").to_ascii_lowercase()
}

fn all_blocks(map: &mut Map) -> impl Iterator<Item = &mut Block> {
    let own = map.entities.iter_mut().flat_map(|e| e.blocks.iter_mut());
    map.blocks.iter_mut().chain(own)
}

/// Materials the map brings along whose picture it forgot.
fn without_picture(map: &mut Map, library: &MaterialLibrary) -> BTreeSet<String> {
    let used: BTreeSet<String> = all_blocks(map)
        .flat_map(|b| b.faces.iter().map(|f| clean(&f.material)))
        .collect();
    let forgotten = used.into_iter().filter(|name| {
        let texture = library
            .read_vmt(name)
            .ok()
            .and_then(|text| value_of(&text, "$basetexture"));
        texture.is_some_and(|t| {
            let t = clean(t.trim_end_matches(".vtf"));
            // Names like `_rt_Camera` are pictures the game paints itself.
            !t.starts_with('_') && look_of_texture(library, &t).is_none()
        })
    });
    forgotten.collect()
}

fn replace_materials(
    map: &mut Map,
    library: &MaterialLibrary,
    missing: &BTreeSet<String>,
    looks: &BTreeMap<String, BspMaterialLook>,
) -> usize {
    let mut stand_ins = StandIns::new(library);
    let mut known: BTreeMap<(String, bool), (String, [u32; 2])> = BTreeMap::new();
    for block in all_blocks(map) {
        for face in &mut block.faces {
            let name = clean(&face.material);
            if !missing.contains(&name) {
                continue;
            }
            let look = looks.get(&name).copied().unwrap_or_default();
            let terrain = face.displacement.is_some() && name.contains("blend");
            let (new, size) = known
                .entry((name, terrain))
                .or_insert_with_key(|(name, _)| {
                    let found = stand_ins.find(name, look, terrain);
                    found.unwrap_or_else(|| (NO_TEXTURE.to_owned(), [0, 0]))
                });
            face.material.clone_from(new);
            // The picture keeps its size on the wall, whatever its resolution is.
            for (axis, (old, new)) in [&mut face.u_axis, &mut face.v_axis]
                .into_iter()
                .zip(look.size.into_iter().zip(*size))
            {
                keep_size(axis, old, new);
            }
        }
    }
    known.len()
}

fn keep_size(axis: &mut UvAxis, old: u32, new: u32) {
    if old > 0 && new > 0 {
        let ratio = f64::from(old) / f64::from(new);
        axis.scale *= ratio;
        axis.offset /= ratio;
    }
}

/// Decals, overlays and sprites whose texture is missing would show a checkerboard.
fn remove_pictures(map: &mut Map, missing: &BTreeSet<String>) -> usize {
    let before = map.entities.len();
    map.entities.retain(|e| {
        let key = match e.classname.to_ascii_lowercase().as_str() {
            "info_overlay" => "material",
            "infodecal" | "info_projecteddecal" => "texture",
            "env_sprite" | "env_glow" | "env_sprite_oriented" => "model",
            _ => return true,
        };
        let name = prop(e, key).map(clean).unwrap_or_default();
        let name = name.strip_prefix("materials/").unwrap_or(&name);
        !missing.contains(name.strip_suffix(".vmt").unwrap_or(name))
    });
    before - map.entities.len()
}

/// Models the map brings along but without their textures would be pink. They get a similar texture
/// under the name they look for. Returns how many models that were.
fn paint_bare_models(map: &Map, catalog: &AssetCatalog, own_files: &Path) -> usize {
    let props = map
        .entities
        .iter()
        .filter(|e| e.classname.to_ascii_lowercase().starts_with("prop_"));
    let models: BTreeSet<String> = props
        .filter_map(|e| Some(clean(prop(e, "model")?)))
        .collect();
    let shapes: Vec<_> = models
        .into_iter()
        .filter_map(|model| Some((catalog.inspect_model(&model)?, model)))
        .collect();
    let Ok(guard) = catalog.materials.read() else {
        return 0;
    };
    let Some(library) = guard.as_ref() else {
        return 0;
    };
    let mut stand_ins = StandIns::new(library);
    let gray = BspMaterialLook {
        color: [0.15; 3],
        size: [0, 0],
    };
    let has_picture = |material: &str| {
        let text = library.read_vmt(material).unwrap_or_default();
        value_of(&text, "$basetexture")
            .is_some_and(|t| look_of_texture(library, &clean(t.trim_end_matches(".vtf"))).is_some())
    };
    let mut painted = 0;
    for (shape, model) in shapes {
        let mut is_bare = false;
        for texture in &shape.textures {
            let folders = shape.cdmaterials.iter().map(|dir| clean(dir));
            let names = folders.map(|dir| format!("{}/{}", dir.trim_matches('/'), clean(texture)));
            let names = names.chain([clean(texture)]);
            let names: Vec<String> = names
                .map(|n| n.trim_start_matches('/').to_owned())
                .collect();
            let is_safe = |name: &&String| !name.contains("..") && !name.contains(':');
            let Some(own_name) = names.iter().find(is_safe) else {
                continue;
            };
            if names.iter().any(|name| has_picture(name)) {
                continue;
            }
            let wanted = format!("{own_name} {model}");
            let picture = stand_ins
                .find(&wanted, gray, false)
                .and_then(|(material, _)| {
                    value_of(&library.read_vmt(&material).ok()?, "$basetexture")
                });
            let Some(picture) = picture else { continue };
            let text = format!("\"VertexLitGeneric\"\n{{\n\t\"$basetexture\" \"{picture}\"\n}}\n");
            let file = own_files.join("materials").join(format!("{own_name}.vmt"));
            let folder = file.parent().map(std::fs::create_dir_all);
            is_bare |=
                folder.is_some_and(|made| made.is_ok()) && std::fs::write(file, text).is_ok();
        }
        painted += usize::from(is_bare);
    }
    painted
}

fn replace_models(
    map: &mut Map,
    catalog: &AssetCatalog,
    missing: &BTreeSet<String>,
) -> (usize, usize) {
    let (before, mut replaced) = (map.entities.len(), 0);
    let model_of = |e: &omni_map::Entity| prop(e, "model").map(clean);
    map.entities.retain_mut(|e| {
        let Some(model) = model_of(e).filter(|m| missing.contains(m)) else {
            return true;
        };
        let is_prop = e.classname.to_ascii_lowercase().starts_with("prop_");
        let new = model_stand_in(&model).filter(|_| is_prop);
        let Some(shape) = new.and_then(|new| catalog.inspect_model(new)) else {
            return false;
        };
        // Most models of other games have their origin at the bottom.
        if let Some(place) = e.origin() {
            let lift = glam::DVec3::Z * f64::from(-shape.hull_min[2]);
            e.properties
                .retain(|k, _| !k.eq_ignore_ascii_case("origin"));
            e.properties
                .insert("origin".to_owned(), format_origin(place + lift));
        }
        e.properties
            .retain(|k, _| !(k.eq_ignore_ascii_case("model") || k.eq_ignore_ascii_case("skin")));
        let new = new.unwrap_or_default().to_owned();
        e.properties.insert("model".to_owned(), new);
        replaced += 1;
        true
    });
    (replaced, before - map.entities.len())
}
