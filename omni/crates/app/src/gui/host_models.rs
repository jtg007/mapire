//! Shared Empires VPK texture, StudioMDL 3D mesh uploader, and cached StudioMDL bounds resolver
//! for both the live `StudioHost` viewport and headless `ViewLookProvider` captures ("Eine Karte").

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, OnceLock};

use glam::DVec3;
use omni_session::{
    Map, SessionBlendMaterial, SessionModelMesh, SessionTexture, SynthesizedTextureSet,
    global_asset_catalog,
};
use omni_view::{
    BlendMaterialUpload, BvhTriInput, SkyboxUpload, TextureUpload, TriBvh, ViewModelAsset,
    ViewModelSubmesh, ViewModelVertex, canonical_material_key, entity_model_lookup_key,
    entity_skin, is_non_solid_tool_material,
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

type CachedModelPickEntry = ([f32; 3], [f32; 3], Arc<TriBvh>);

fn is_valid_bounds(mn: [f32; 3], mx: [f32; 3]) -> bool {
    (0..3).all(|i| mn[i].is_finite() && mx[i].is_finite() && mx[i] > mn[i])
}

fn cached_model_pick_entry(mdl_path: &str) -> Option<CachedModelPickEntry> {
    static CACHE: OnceLock<Mutex<BTreeMap<String, Option<CachedModelPickEntry>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(entry) = guard.get(mdl_path)
    {
        return entry.clone();
    }
    let built = global_asset_catalog()
        .load_model_mesh(mdl_path, 0)
        .and_then(|mesh| {
            let mut tris = Vec::new();
            for sub in &mesh.submeshes {
                let n = sub.vertices.len();
                for tri in sub.indices.chunks_exact(3) {
                    let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                    if i0 >= n || i1 >= n || i2 >= n {
                        continue;
                    }
                    tris.push(BvhTriInput {
                        v0: DVec3::from_array(sub.vertices[i0].position.map(f64::from)),
                        v1: DVec3::from_array(sub.vertices[i1].position.map(f64::from)),
                        v2: DVec3::from_array(sub.vertices[i2].position.map(f64::from)),
                        payload: 0,
                    });
                }
            }
            (!tris.is_empty() && is_valid_bounds(mesh.bounds_min, mesh.bounds_max)).then(|| {
                (
                    mesh.bounds_min,
                    mesh.bounds_max,
                    Arc::new(TriBvh::build(&tris)),
                )
            })
        });
    if let Ok(mut guard) = cache.lock() {
        if guard.len() > 256 {
            guard.clear();
        }
        guard.insert(mdl_path.to_owned(), built.clone());
    }
    built
}

/// Resolves cached tight StudioMDL local bounds (`(min, max)`) for all point entities in `map`
/// that carry a `.mdl` model or FGD `studio(...)`, keyed by [`entity_model_lookup_key`].
/// Prefers the actual rendered LOD0 vertex bounds (`load_model_mesh`) so picking, gizmos, and
/// selection cages match rendered 3D geometry even when an MDL header `hull` is rotated/oversized.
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
        if let Some((mn, mx, _)) = cached_model_pick_entry(&mdl_path) {
            out.insert(key, (mn, mx));
        } else if let Some(hdr) = catalog.inspect_model(&mdl_path)
            && is_valid_bounds(hdr.hull_min, hdr.hull_max)
        {
            out.insert(key, (hdr.hull_min, hdr.hull_max));
        }
    }
    out
}

/// Resolves cached local-space [`TriBvh`] meshes for all StudioMDL point entities in `map`
/// (keyed like [`collect_entity_model_bounds`]) so picking tests actual tree/prop triangles
/// instead of blocking clicks through empty bounding-box air.
pub(crate) fn collect_entity_model_pick_bvhs(map: &Map) -> BTreeMap<String, Arc<TriBvh>> {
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
        if let Some((_, _, bvh)) = cached_model_pick_entry(&mdl_path) {
            out.insert(key, bvh);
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
