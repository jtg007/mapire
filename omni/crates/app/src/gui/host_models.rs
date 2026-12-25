//! Shared Empires VPK texture, StudioMDL 3D mesh uploader, and cached StudioMDL bounds resolver
//! for both the live `StudioHost` viewport and headless `ViewLookProvider` captures ("Eine Karte").

use std::collections::{BTreeMap, BTreeSet};

use omni_session::{
    Map, SessionBlendMaterial, SessionModelMesh, SessionTexture, SynthesizedTextureSet,
    global_asset_catalog,
};
use omni_view::{
    BlendMaterialUpload, SkyboxUpload, TextureUpload, ViewModelAsset, ViewModelSubmesh,
    ViewModelVertex, canonical_material_key, entity_model_lookup_key, entity_skin,
    is_non_solid_tool_material,
};

/// Extracts the normalized lowercase `skyname` from `map.world_properties` (if present).
pub(crate) fn extract_map_skyname(map: &Map) -> Option<String> {
    map.world_properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("skyname"))
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
}

/// Resolves a GPU `SkyboxUpload` when `map`'s `skyname` differs from `current_loaded`.
pub(crate) fn resolve_map_skybox_upload(
    map: &Map,
    current_loaded: Option<&str>,
) -> Option<SkyboxUpload> {
    let skyname = extract_map_skyname(map)?;
    if current_loaded == Some(skyname.as_str()) {
        return None;
    }
    let decoded = global_asset_catalog().load_skybox_cubemap(&skyname)?;
    Some(SkyboxUpload {
        skyname: decoded.skyname,
        face_size: decoded.face_size,
        faces_rgba8: decoded.faces_rgba8,
    })
}

pub(crate) fn to_texture_upload(tex: SessionTexture) -> TextureUpload {
    TextureUpload {
        material: tex.material,
        width: tex.width,
        height: tex.height,
        rgba8: tex.rgba8,
    }
}

/// Converts a decoded [`SessionBlendMaterial`] into a GPU [`BlendMaterialUpload`].
pub(crate) fn to_blend_material_upload(mat: SessionBlendMaterial) -> BlendMaterialUpload {
    BlendMaterialUpload {
        material: mat.material,
        base: to_texture_upload(mat.base),
        base2: mat.base2.map(to_texture_upload),
        blend_modulate: mat.blend_modulate.map(to_texture_upload),
        base_transform: mat.base_transform,
        base2_transform: mat.base2_transform,
        blend_mask_transform: mat.blend_mask_transform,
        seamless_scale: mat.seamless_scale,
    }
}

/// Converts a synthesized isotropic `_vN` texture triad into a GPU [`BlendMaterialUpload`].
pub(crate) fn synth_to_blend_upload(set: &SynthesizedTextureSet) -> BlendMaterialUpload {
    BlendMaterialUpload {
        material: set.material_name.clone(),
        base: TextureUpload {
            material: set.base1_name.clone(),
            width: set.size,
            height: set.size,
            rgba8: set.base1_rgba8.clone(),
        },
        base2: Some(TextureUpload {
            material: set.base2_name.clone(),
            width: set.size,
            height: set.size,
            rgba8: set.base2_rgba8.clone(),
        }),
        blend_modulate: Some(TextureUpload {
            material: set.modulate_name.clone(),
            width: set.size,
            height: set.size,
            rgba8: set.modulate_rgba8.clone(),
        }),
        base_transform: [1.0, 1.0, 0.0, 0.0],
        base2_transform: [1.0, 1.0, 0.0, 0.0],
        blend_mask_transform: [1.0, 1.0, 0.0, 0.0],
        seamless_scale: Some(0.0025),
    }
}

pub(crate) fn to_view_model_asset(key: String, mesh: SessionModelMesh) -> ViewModelAsset {
    let submeshes = mesh
        .submeshes
        .into_iter()
        .map(|sub| ViewModelSubmesh {
            vertices: sub
                .vertices
                .into_iter()
                .map(|v| ViewModelVertex {
                    position: v.position,
                    normal: v.normal,
                    uv: v.uv,
                })
                .collect(),
            indices: sub.indices,
            material: sub.material,
            alpha_test: sub.alpha_test,
            translucent: sub.translucent,
            no_cull: sub.no_cull,
            unlit: sub.unlit,
            tint_rgb: sub.tint_rgb,
        })
        .collect();
    ViewModelAsset {
        key,
        submeshes,
        bounds_min: mesh.bounds_min,
        bounds_max: mesh.bounds_max,
    }
}

/// Resolves cached tight StudioMDL local bounds (`(hull_min, hull_max)`) for all point entities
/// in `map` that carry a `.mdl` model or FGD `studio(...)`, keyed by [`entity_model_lookup_key`].
/// Used by `ScenePicker`, `selection_bounds`, Move Gizmo, and HU+Meter HUD so 400-HU trees and
/// custom props pick and measure identically to their rendered 3D mesh.
pub(crate) fn collect_entity_model_bounds(map: &Map) -> BTreeMap<String, ([f32; 3], [f32; 3])> {
    let catalog = global_asset_catalog();
    if !catalog.has_live_models() {
        return BTreeMap::new();
    }
    let mut out = BTreeMap::new();
    for entity in &map.entities {
        if entity.is_brush_entity() || entity.origin().is_none() {
            continue;
        }
        let key = entity_model_lookup_key(entity);
        if out.contains_key(&key) {
            continue;
        }
        let Some(mdl_path) =
            catalog.resolve_entity_model_path(&entity.classname, &entity.properties)
        else {
            continue;
        };
        if let Some(hdr) = catalog.inspect_model(&mdl_path) {
            let valid = (0..3).all(|i| {
                hdr.hull_min[i].is_finite()
                    && hdr.hull_max[i].is_finite()
                    && hdr.hull_max[i] > hdr.hull_min[i]
            });
            if valid {
                out.insert(key, (hdr.hull_min, hdr.hull_max));
            }
        }
    }
    out
}

/// Assets the persistent offscreen renderer does not have yet.
#[derive(Default)]
pub(crate) struct OffscreenAssets {
    pub textures: Vec<TextureUpload>,
    pub blend_materials: Vec<BlendMaterialUpload>,
    pub models: Vec<ViewModelAsset>,
    /// Overlay and decal images with their natural size.
    pub decals: Vec<(TextureUpload, [f64; 2])>,
}

/// Collects newly referenced VPK brush textures, `WorldVertexTransition` blend materials,
/// StudioMDL 3D meshes, and model textures for headless `OffscreenRenderer` / `ViewLookProvider`,
/// skipping assets already uploaded into the persistent offscreen renderer.
pub(crate) fn collect_new_map_assets_for_offscreen(
    map: &Map,
    uploaded_mats: &mut BTreeSet<String>,
    uploaded_models: &mut BTreeSet<String>,
) -> OffscreenAssets {
    let catalog = global_asset_catalog();
    let OffscreenAssets {
        mut textures,
        mut blend_materials,
        mut models,
        mut decals,
    } = OffscreenAssets::default();

    if catalog.has_live_materials() {
        for material in map.entities.iter().filter_map(omni_view::overlay_material) {
            if uploaded_mats.insert(omni_view::decal_texture_key(material))
                && let Some(decal) = catalog.load_decal(material)
            {
                decals.push((to_texture_upload(decal.texture), decal.size_hu));
            }
        }
    }

    for block in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        for face in &block.faces {
            if is_non_solid_tool_material(&face.material) {
                continue;
            }
            let mat_key = canonical_material_key(&face.material);
            if mat_key.starts_with("omni_synth/") {
                if uploaded_mats.insert(mat_key)
                    && let Some(synth) =
                        omni_session::synthesize_material_by_name(&face.material, 256)
                {
                    blend_materials.push(synth_to_blend_upload(&synth));
                }
                continue;
            }
            if catalog.has_live_materials() && uploaded_mats.insert(mat_key) {
                match catalog.load_blend_material(&face.material) {
                    Some(blend) if blend.base2.is_some() || blend.blend_modulate.is_some() => {
                        blend_materials.push(to_blend_material_upload(blend));
                    }
                    Some(blend) => {
                        textures.push(to_texture_upload(blend.base));
                    }
                    None => {}
                }
            }
        }
    }

    if catalog.has_live_models() {
        for entity in &map.entities {
            if entity.is_brush_entity() || entity.origin().is_none() {
                continue;
            }
            let lookup_key = entity_model_lookup_key(entity);
            if !uploaded_models.insert(lookup_key.clone()) {
                continue;
            }
            let Some(mdl_path) =
                catalog.resolve_entity_model_path(&entity.classname, &entity.properties)
            else {
                continue;
            };
            let skin = entity_skin(entity);
            let Some(mesh) = catalog.load_model_mesh(&mdl_path, skin) else {
                continue;
            };
            if catalog.has_live_materials() {
                for sub in &mesh.submeshes {
                    let mat_key = canonical_material_key(&sub.material);
                    if uploaded_mats.insert(mat_key)
                        && let Some(tex) = catalog.load_texture_rgba(&sub.material)
                    {
                        textures.push(to_texture_upload(tex));
                    }
                }
            }
            models.push(to_view_model_asset(lookup_key, mesh));
        }
    }

    OffscreenAssets {
        textures,
        blend_materials,
        models,
        decals,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_session::SessionTexture;

    #[test]
    fn blend_material_upload_preserves_layers_and_transforms() {
        let mk = |name: &str, rgba: [u8; 4]| SessionTexture {
            material: name.to_owned(),
            width: 1,
            height: 1,
            rgba8: rgba.to_vec(),
        };
        let upload = to_blend_material_upload(SessionBlendMaterial {
            material: "common/nature/blend_grass_mud_003".to_owned(),
            base: mk("grass", [20, 140, 30, 255]),
            base2: Some(mk("mud", [110, 80, 50, 255])),
            blend_modulate: Some(mk("mod", [128, 255, 0, 255])),
            base_transform: [1.0, 1.0, 0.0, 0.0],
            base2_transform: [2.0, 2.0, 0.25, 0.5],
            blend_mask_transform: [0.5, 0.5, 0.1, 0.2],
            seamless_scale: Some(0.002),
        });
        assert_eq!(upload.material, "common/nature/blend_grass_mud_003");
        assert_eq!(upload.base.rgba8, vec![20, 140, 30, 255]);
        assert_eq!(upload.base2.as_ref().unwrap().rgba8, vec![110, 80, 50, 255]);
        assert_eq!(
            upload.blend_modulate.as_ref().unwrap().rgba8,
            vec![128, 255, 0, 255]
        );
        assert_eq!(upload.base2_transform, [2.0, 2.0, 0.25, 0.5]);
        assert_eq!(upload.blend_mask_transform, [0.5, 0.5, 0.1, 0.2]);
        assert_eq!(upload.seamless_scale, Some(0.002));
    }
}
