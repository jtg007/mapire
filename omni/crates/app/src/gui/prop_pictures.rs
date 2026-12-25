//! Small pictures of models, drawn by a worker so that the window never waits for them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;

use egui::{ColorImage, TextureHandle, TextureOptions};
use omni_session::{GroundProp, global_asset_catalog};
use omni_view::render_model_preview_software;

use crate::gui::host_models::{to_texture_upload, to_view_model_asset};

pub(crate) const PICTURE_W: u32 = 192;
pub(crate) const PICTURE_H: u32 = 168;
const TEXTURE_PX: u32 = 256;

type Key = (String, i32);

#[derive(Clone, Default)]
struct Pictures {
    asked: BTreeSet<Key>,
    ready: Arc<Mutex<Vec<(Key, ColorImage)>>>,
    textures: BTreeMap<Key, TextureHandle>,
}

/// Pictures of all `props` that are ready by now. Missing ones appear in one of the next frames;
/// models that are not installed never do.
pub(crate) fn prop_pictures(
    ctx: &egui::Context,
    props: &[GroundProp],
) -> Vec<Option<TextureHandle>> {
    if !global_asset_catalog().has_live_models() {
        return vec![None; props.len()];
    }
    let id = egui::Id::unique("omni_ground_prop_pictures");
    let mut pics = ctx
        .data_mut(|d| d.get_temp::<Pictures>(id))
        .unwrap_or_default();
    let ready = std::mem::take(&mut *pics.ready.lock().unwrap_or_else(PoisonError::into_inner));
    for ((model, skin), image) in ready {
        let name = format!("ground_prop_{model}_{skin}");
        let texture = ctx.load_texture(name, image, TextureOptions::LINEAR);
        pics.textures.insert((model, skin), texture);
    }
    let keys: Vec<Key> = props.iter().map(|p| (p.model.clone(), p.skin)).collect();
    let missing: Vec<Key> = keys
        .iter()
        .filter(|k| pics.asked.insert((*k).clone()))
        .cloned()
        .collect();
    if !missing.is_empty() {
        let (ready, ctx) = (Arc::clone(&pics.ready), ctx.clone());
        thread::spawn(move || {
            for key in missing {
                if let Some(image) = picture(&key.0, key.1) {
                    let mut ready = ready.lock().unwrap_or_else(PoisonError::into_inner);
                    ready.push((key, image));
                    drop(ready);
                    ctx.request_repaint();
                }
            }
        });
    }
    let out = keys.iter().map(|k| pics.textures.get(k).cloned()).collect();
    ctx.data_mut(|d| d.insert_temp(id, pics));
    out
}

fn picture(model: &str, skin: i32) -> Option<ColorImage> {
    let catalog = global_asset_catalog();
    let mesh = catalog.load_model_mesh(model, skin)?;
    let materials: BTreeSet<String> = mesh.submeshes.iter().map(|s| s.material.clone()).collect();
    let textures: Vec<_> = materials
        .iter()
        .filter_map(|m| catalog.load_texture_thumbnail(m, TEXTURE_PX))
        .map(to_texture_upload)
        .collect();
    let asset = to_view_model_asset(model.to_owned(), mesh);
    let rgba = render_model_preview_software(&asset, &textures, 30.0, PICTURE_W, PICTURE_H);
    let size = [PICTURE_W as usize, PICTURE_H as usize];
    Some(ColorImage::from_rgba_unmultiplied(size, &rgba))
}
