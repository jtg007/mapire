//! `WorldVertexTransition` blend material DTO and catalog helpers for [`AssetCatalog`].

use std::path::Path;

use omni_source::{DecodedBlendMaterial, DecodedTexture, MaterialLibrary};

use crate::assets::{AssetCatalog, SessionTexture};
use crate::cheap_ground::material_key;

const BUILTIN_BLEND_MATERIALS: &[&str] = &[
    "common/nature/blend_grass_mud_003",
    "nature/blendgrassgravel001a",
    "nature/blenddirtgrass001a",
    "nature/blendcliffgrass001a",
];

/// Decoded `WorldVertexTransition` (or single-layer) material with optional secondary layer and
/// `$blendmodulatetexture` mask ready for off-thread streaming and `omni-view` GPU upload.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionBlendMaterial {
    pub material: String,
    pub base: SessionTexture,
    pub base2: Option<SessionTexture>,
    pub blend_modulate: Option<SessionTexture>,
    pub base_transform: [f32; 4],
    pub base2_transform: [f32; 4],
    pub blend_mask_transform: [f32; 4],
    /// `$seamless_scale`: repeats per HU of a texture projected from three sides.
    pub seamless_scale: Option<f32>,
}

impl AssetCatalog {
    /// Decodes `$basetexture` plus optional `$basetexture2` and `$blendmodulatetexture` for
    /// `WorldVertexTransition` displacement materials (returns `None` if absent or unreadable).
    pub fn load_blend_material(&self, material: &str) -> Option<SessionBlendMaterial> {
        let library = self.materials.read().ok()?;
        let library = library.as_ref()?;
        let decoded = library.load_blend_material(material).ok()?;
        // The live check may not read files, so the loader leaves it a note.
        if let Ok(mut known) = self.ground_notes.lock() {
            let key = material_key(material);
            match library.projected_ground(&key) {
                Some(ground) => known.insert(key, ground.obstacle().map(str::to_owned)),
                None => known.remove(&key),
            };
        }
        Some(from_decoded_blend(decoded))
    }

    /// Lists terrain blend materials sorted deterministically with Empires `common/nature/blend*`
    /// and `nature/blend*` first, excluding `dev/`, `tools/`, and `models/`.
    ///
    /// Lazily caches the full sorted blend catalog once per [`AssetCatalog`] so UI repaints never
    /// rescan all VPK materials per frame. Falls back to built-in names when VPKs are absent.
    pub fn list_blend_materials(&self, query: &str, limit: usize) -> Vec<String> {
        let all = self.blend_materials.get_or_init(|| {
            let mut hits: Vec<(u8, String, String)> = if let Ok(guard) = self.materials.read()
                && let Some(lib) = guard.as_ref()
            {
                filter_blend_candidates(
                    MaterialLibrary::all_materials(lib)
                        .iter()
                        .map(String::as_str),
                )
            } else {
                filter_blend_candidates(BUILTIN_BLEND_MATERIALS.iter().copied())
            };
            hits.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            hits.into_iter().map(|(_, _, orig)| orig).collect()
        });
        let q = normalize_mat_path(query);
        let cap = limit.max(1);
        if q.is_empty() {
            return all.iter().take(cap).cloned().collect();
        }
        all.iter()
            .filter(|m| normalize_mat_path(m).contains(&q))
            .take(cap)
            .cloned()
            .collect()
    }
}

/// Loads a project-local `WorldVertexTransition` (or single-layer) blend material from
/// `<project_dir>/materials` so reopened projects with synthesized `_vN` textures render cleanly
/// without modifying the global game VPK catalog.
pub fn load_project_blend_material(
    project_dir: &Path,
    material: &str,
) -> Option<SessionBlendMaterial> {
    if !project_dir.join("materials").is_dir() {
        return None;
    }
    let lib = MaterialLibrary::from_sources(vec![project_dir.to_path_buf()], Vec::new());
    let decoded = lib.load_blend_material(material).ok()?;
    Some(from_decoded_blend(decoded))
}

fn filter_blend_candidates<'a>(items: impl Iterator<Item = &'a str>) -> Vec<(u8, String, String)> {
    items
        .filter_map(|raw| {
            let low = normalize_mat_path(raw);
            if !low.contains("blend")
                || low.starts_with("dev/")
                || low.starts_with("tools/")
                || low.starts_with("models/")
            {
                return None;
            }
            Some((blend_priority_rank(&low), low, raw.to_owned()))
        })
        .collect()
}

fn blend_priority_rank(low: &str) -> u8 {
    if low.starts_with("common/nature/blend") {
        0
    } else if low.starts_with("nature/blend") {
        1
    } else {
        2
    }
}

fn normalize_mat_path(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

fn to_session_texture(tex: DecodedTexture) -> SessionTexture {
    SessionTexture {
        material: tex.material,
        width: tex.width,
        height: tex.height,
        rgba8: tex.rgba8,
    }
}

fn from_decoded_blend(decoded: DecodedBlendMaterial) -> SessionBlendMaterial {
    SessionBlendMaterial {
        material: decoded.material,
        base: to_session_texture(decoded.base),
        base2: decoded.base2.map(to_session_texture),
        blend_modulate: decoded.blend_modulate.map(to_session_texture),
        base_transform: decoded.base_transform,
        base2_transform: decoded.base2_transform,
        blend_mask_transform: decoded.blend_mask_transform,
        seamless_scale: decoded.seamless_scale,
    }
}
