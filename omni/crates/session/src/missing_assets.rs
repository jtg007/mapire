//! Finds models, materials, sounds and effects that a map uses but that neither the game nor the
//! project has, and hints for objects that were just created with such a mistake.

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{AssetKind, Block, CheckContext, Entity, Map, MissingAsset};

use crate::asset_global::global_asset_catalog;
use crate::assets::AssetCatalog;
use crate::command_hints::closest_names;

/// A game folder with fewer files than this is no complete installation, so nothing is reported.
const COMPLETE_GAME_FILES: usize = 1000;
/// The class list that Mapire brings along is shorter than that of the game.
const COMPLETE_CLASS_LIST: usize = 200;
const MAX_WARNINGS: usize = 8;
/// Materials that Mapire writes when it saves or builds the map.
const WRITTEN_LATER: &[&str] = &["omni_synth/", "omni_sky/", "omni_detail/"];

type References = BTreeMap<(AssetKind, String), Vec<String>>;

fn clean_path(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

fn material_name(raw: &str) -> String {
    let path = clean_path(raw);
    let name = path.strip_prefix("materials/").unwrap_or(&path);
    name.strip_suffix(".vmt").unwrap_or(name).to_owned()
}

fn prop<'a>(e: &'a Entity, key: &str) -> Option<&'a str> {
    e.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

/// Everything `map` refers to. With `only`, just what these objects refer to.
fn references(map: &Map, only: Option<&BTreeSet<&str>>) -> References {
    let wanted = |id: &str| only.is_none_or(|ids| ids.contains(id));
    let mut out = References::new();
    let mut add = |kind: AssetKind, name: String, id: &str| {
        if name.is_empty() {
            return;
        }
        let users = out.entry((kind, name)).or_default();
        if users.last().is_none_or(|last| last != id) {
            users.push(id.to_owned());
        }
    };
    let faces = |block: &Block| -> BTreeSet<String> {
        let raw: BTreeSet<&str> = block.faces.iter().map(|f| f.material.as_str()).collect();
        raw.into_iter().map(material_name).collect()
    };
    for block in map.blocks.iter().filter(|b| wanted(&b.id)) {
        for name in faces(block) {
            add(AssetKind::Material, name, &block.id);
        }
    }
    if wanted("world") {
        let sky = map.world_properties.iter();
        let sky = sky.filter(|(k, v)| k.eq_ignore_ascii_case("skyname") && !v.trim().is_empty());
        for (_, name) in sky {
            let side = format!("skybox/{}rt", name.trim().to_ascii_lowercase());
            add(AssetKind::Material, side, "world");
        }
    }
    for e in map.entities.iter().filter(|e| wanted(&e.id)) {
        for name in e.blocks.iter().flat_map(faces) {
            add(AssetKind::Material, name, &e.id);
        }
        if let Some(model) = prop(e, "model") {
            let path = clean_path(model);
            if path.ends_with(".mdl") {
                add(AssetKind::Model, path, &e.id);
            } else if path.ends_with(".vmt") {
                add(AssetKind::Material, material_name(&path), &e.id);
            }
        }
        let class = e.classname.to_ascii_lowercase();
        match class.as_str() {
            "info_overlay" | "info_overlay_accessor" => {
                if let Some(m) = prop(e, "material") {
                    add(AssetKind::Material, material_name(m), &e.id);
                }
            }
            "infodecal" | "info_projecteddecal" => {
                if let Some(m) = prop(e, "texture") {
                    add(AssetKind::Material, material_name(m), &e.id);
                }
            }
            "ambient_generic" => {
                // Names without a file ending are entries of a sound script.
                let path = prop(e, "message").map(clean_path).unwrap_or_default();
                let path = path.trim_start_matches(|c: char| "*#@><^)}!?$~`".contains(c));
                if path.ends_with(".wav") || path.ends_with(".mp3") {
                    add(AssetKind::Sound, path.to_owned(), &e.id);
                }
            }
            "env_soundscape" | "env_soundscape_triggerable" => {
                if let Some(name) = prop(e, "soundscape") {
                    add(AssetKind::Soundscape, name.to_ascii_lowercase(), &e.id);
                }
            }
            "info_particle_system" => {
                if let Some(name) = prop(e, "effect_name") {
                    add(AssetKind::Particle, name.to_ascii_lowercase(), &e.id);
                }
            }
            _ => {}
        }
    }
    out
}

impl AssetCatalog {
    /// `None` when that cannot be told because no complete game is installed here.
    fn has_asset(&self, kind: AssetKind, name: &str) -> Option<bool> {
        match kind {
            AssetKind::Model => {
                let guard = self.models.read().ok()?;
                let lib = guard.as_ref().filter(|l| l.len() >= COMPLETE_GAME_FILES)?;
                Some(lib.has_model(name))
            }
            AssetKind::Material => {
                if WRITTEN_LATER.iter().any(|p| name.starts_with(p)) {
                    return Some(true);
                }
                let guard = self.materials.read().ok()?;
                let lib = guard.as_ref().filter(|l| l.len() >= COMPLETE_GAME_FILES)?;
                Some(lib.has_asset(&format!("materials/{name}.vmt")))
            }
            _ => {
                let own = self.project_media();
                let game = self.audio_vfx();
                if !game.is_live() {
                    return None;
                }
                Some([own.as_ref(), Some(game)].into_iter().flatten().any(|lib| {
                    match kind {
                        AssetKind::Sound => lib
                            .sounds()
                            .binary_search_by(|s| s.path.as_str().cmp(name))
                            .is_ok(),
                        AssetKind::Soundscape => lib
                            .soundscapes()
                            .iter()
                            .any(|s| s.name.eq_ignore_ascii_case(name)),
                        _ => lib
                            .particles()
                            .iter()
                            .any(|p| p.name.eq_ignore_ascii_case(name)),
                    }
                }))
            }
        }
    }

    /// Files and effects that `map` (or just the objects `only`) uses although they do not exist.
    pub(crate) fn missing_assets(
        &self,
        map: &Map,
        only: Option<&BTreeSet<&str>>,
    ) -> Vec<MissingAsset> {
        let mut missing = references(map, only);
        missing.retain(|(kind, name), _| self.has_asset(*kind, name) == Some(false));
        // The first own texture or model may have been added while the project was open.
        if !missing.is_empty() && self.mount_new_project_folders() {
            missing.retain(|(kind, name), _| self.has_asset(*kind, name) == Some(false));
        }
        missing
            .into_iter()
            .map(|((kind, name), used_by)| MissingAsset {
                kind,
                name,
                used_by,
            })
            .collect()
    }

    /// The part of the last answer of `missing_assets` that still holds for `map`; reads no files.
    pub(crate) fn known_missing_assets(&self, map: &Map) -> Vec<MissingAsset> {
        let known: BTreeSet<(AssetKind, String)> = match self.missing_notes.lock() {
            Ok(notes) if !notes.is_empty() => {
                notes.iter().map(|a| (a.kind, a.name.clone())).collect()
            }
            _ => return Vec::new(),
        };
        references(map, None)
            .into_iter()
            .filter(|(key, _)| known.contains(key))
            .map(|((kind, name), used_by)| MissingAsset {
                kind,
                name,
                used_by,
            })
            .collect()
    }

    pub(crate) fn knows_all_classes(&self) -> bool {
        self.entity_class_count() >= COMPLETE_CLASS_LIST
    }

    fn closest_asset(&self, kind: AssetKind, name: &str) -> Vec<String> {
        // Mistakes mostly sit in the file name, so that is compared within all folders.
        let stem = |path: &str| path.rsplit('/').next().unwrap_or(path).to_owned();
        let pick = |all: &[String]| {
            let wanted = stem(name);
            let stems: Vec<String> = all.iter().map(|p| stem(p)).collect();
            let near = closest_names(&wanted, stems.iter().map(String::as_str), 1);
            let same_folder = closest_names(name, all.iter().map(String::as_str), 1);
            let by_stem = near
                .first()
                .and_then(|n| stems.iter().position(|s| s == n))
                .map(|i| all[i].clone());
            same_folder.into_iter().chain(by_stem).take(1).collect()
        };
        match kind {
            AssetKind::Model => match self.models.read() {
                Ok(g) => g.as_ref().map(|l| pick(l.all_models())).unwrap_or_default(),
                Err(_) => Vec::new(),
            },
            AssetKind::Material => match self.materials.read() {
                Ok(g) => g
                    .as_ref()
                    .map(|l| pick(l.all_materials()))
                    .unwrap_or_default(),
                Err(_) => Vec::new(),
            },
            AssetKind::Sound => {
                let sounds = self.audio_vfx().sounds();
                pick(&sounds.iter().map(|s| s.path.clone()).collect::<Vec<_>>())
            }
            AssetKind::Soundscape => {
                let all = self.audio_vfx().soundscapes();
                closest_names(name, all.iter().map(|s| s.name.as_str()), 1)
            }
            AssetKind::Particle => {
                let all = self.audio_vfx().particles();
                closest_names(name, all.iter().map(|p| p.name.as_str()), 1)
            }
        }
    }
}

/// Mistakes in the objects `ids` that the game would swallow without a word, each with the name
/// that was probably meant.
pub fn object_warnings<'a>(map: &Map, ids: impl IntoIterator<Item = &'a String>) -> Vec<String> {
    let ids: BTreeSet<&str> = ids.into_iter().map(String::as_str).collect();
    if ids.is_empty() {
        return Vec::new();
    }
    let catalog = global_asset_catalog();
    let mut ctx: CheckContext = catalog.check_context().clone();
    ctx.knows_all_classes = catalog.knows_all_classes();
    ctx.missing_assets = catalog.missing_assets(map, Some(&ids));
    let kind_of = |code: &str| {
        ctx.missing_assets.iter().find_map(|a| {
            let suffix = code.strip_prefix("missing_")?;
            let same = serde_json::to_value(a.kind).ok()?.as_str()? == suffix;
            same.then_some(a.kind)
        })
    };
    let mut out = Vec::new();
    for (code, samples) in omni_checks::fgd_schema::reference_mistakes(map, &ctx, &ids) {
        for sample in samples {
            let near = if code == "unknown_class" {
                let all = ctx.known_fgd_classes.iter().map(String::as_str);
                closest_names(&sample, all, 1)
            } else if out.len() < MAX_WARNINGS {
                kind_of(code).map_or_else(Vec::new, |kind| catalog.closest_asset(kind, &sample))
            } else {
                Vec::new()
            };
            let hint = near
                .first()
                .map(|n| format!(" (closest: {n})"))
                .unwrap_or_default();
            out.push(format!("{code}: {sample}{hint}"));
        }
    }
    let more = out.len().saturating_sub(MAX_WARNINGS);
    out.truncate(MAX_WARNINGS);
    if more > 0 {
        out.push(format!("... and {more} more, see check"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first own texture used to stay unknown until the project was saved or opened again.
    #[test]
    fn a_first_own_texture_is_found_while_the_project_is_open() {
        let catalog = AssetCatalog::discover();
        let dir = std::env::temp_dir().join(format!("omni_new_folder_{}", std::process::id()));
        let root = dir.join(".omni_assets/game");
        catalog.set_project_custom_asset_root(Some(root.clone()));
        assert!(!catalog.mount_new_project_folders());

        std::fs::create_dir_all(root.join("materials/city")).unwrap();
        std::fs::write(
            root.join("materials/city/wall.vmt"),
            "\"LightmappedGeneric\" {}",
        )
        .unwrap();
        assert!(!catalog.is_custom_brush_material("city/wall"));
        assert!(catalog.mount_new_project_folders());
        assert!(catalog.is_custom_brush_material("city/wall"));
        assert!(!catalog.mount_new_project_folders(), "nothing new since");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
