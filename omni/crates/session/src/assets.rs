use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock, RwLock};

use omni_map::CheckContext;
use omni_source::{
    AudioVfxLibrary, BannedModelsConfig, DecodedSkybox, FgdCatalog, FgdClass, FgdHelper, FgdIoPort,
    FgdProperty, FgdSpawnflag, MaterialLibrary, MdlHeaderInfo, MdlVertex, ModelLibrary,
    VmtRenderHints, discover_empires_game_dir,
};
use serde::{Deserialize, Serialize};

use crate::assets_71a_ops::CustomRootState;
use crate::assets_catalog::{
    BUILTIN_FALLBACK_PROPS, EntityCategory, PropCatalogEntry, PropCategory, build_check_context,
    build_prop_entry, classify_entity_category, entity_relevance_rank, is_hl2_singleplayer_entity,
    is_non_map_prop_model, prop_relevance_rank, query_requests_hl2_entity,
};
use crate::assets_catalog_materials::{
    MaterialCategory, build_building_first_order, classify_material_category,
    downsample_rgba_thumbnail, is_dev_material, is_non_brush_material, is_source_tool_material,
    material_relevance_rank, query_requests_non_brush, tool_priority_rank,
};
use crate::world_63b_ops::{SkyboxIndex, build_skybox_index};

const BUILTIN_DEV_MATERIALS: &[&str] = &[
    "concrete/concretefloor001a",
    "concrete/concretewall001a",
    "brick/brickwall001a",
    "wood/woodwall003a",
    "nature/grassfloor002a",
    "metal/metalwall001a",
    "dev/dev_measurewall01a",
    "dev/dev_measuregeneric01b",
    "tools/toolsnodraw",
    "tools/toolsclip",
    "tools/toolsplayerclip",
    "tools/toolsskybox",
    "tools/toolstrigger",
];

/// Decoded RGBA8 texture DTO exposed by `omni-session` for `omni-app` / `omni-view`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTexture {
    pub material: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Resolved per-material submesh of a cached StudioMDL model ready for `omni-view` upload.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionModelSubmesh {
    pub vertices: Vec<MdlVertex>,
    pub indices: Vec<u32>,
    pub material: String,
    pub alpha_test: bool,
    pub translucent: bool,
    pub no_cull: bool,
    pub unlit: bool,
    pub tint_rgb: [f32; 3],
}

/// Cached LOD0 StudioMDL geometry & resolved VMT metadata exposed by `omni-session`.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionModelMesh {
    pub model_path: String,
    pub skin: i32,
    pub submeshes: Vec<SessionModelSubmesh>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Compact FGD entity class summary for search results and browsers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FgdClassSummary {
    pub classname: String,
    pub is_solid: bool,
    pub description: String,
}

/// Full FGD entity class metadata including curated Essential Card fields (`<= 5`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FgdClassInfo {
    pub classname: String,
    pub is_solid: bool,
    pub description: String,
    pub studio_model: Option<String>,
    pub color: Option<[u8; 3]>,
    pub size: Option<([f64; 3], [f64; 3])>,
    pub essential_fields: Vec<FgdProperty>,
    pub properties: Vec<FgdProperty>,
    pub spawnflags: Vec<FgdSpawnflag>,
    #[serde(default)]
    pub inputs: Vec<FgdIoPort>,
    #[serde(default)]
    pub outputs: Vec<FgdIoPort>,
    #[serde(default)]
    pub helpers: Vec<FgdHelper>,
}

/// Read-only Empires material, model & FGD facade with graceful fallback when Empires is absent.
#[derive(Debug)]
pub struct AssetCatalog {
    pub(crate) game_dir: Option<PathBuf>,
    pub(crate) audio_vfx: OnceLock<AudioVfxLibrary>,
    pub(crate) materials: RwLock<Option<MaterialLibrary>>,
    pub(crate) blend_materials: OnceLock<Vec<String>>,
    pub(crate) brush_materials: Vec<String>,
    pub(crate) custom_roots: RwLock<CustomRootState>,
    pub(crate) skyboxes: RwLock<SkyboxIndex>,
    pub(crate) models: RwLock<Option<ModelLibrary>>,
    props: Vec<PropCatalogEntry>,
    point_entities: Vec<FgdClassSummary>,
    pub(crate) fgd: FgdCatalog,
    check_context: CheckContext,
    banned: BannedModelsConfig,
    pub(crate) mdl_cache: Mutex<BTreeMap<String, Option<MdlHeaderInfo>>>,
    pub(crate) mesh_cache: Mutex<BTreeMap<(String, i32), Option<SessionModelMesh>>>,
    pub(crate) phy_cache: Mutex<BTreeMap<String, Option<omni_map::PhyModelHulls>>>,
    pub(crate) thumb_cache: Mutex<BTreeMap<String, Option<SessionTexture>>>,
    pub(crate) skybox_cache: Mutex<BTreeMap<String, Option<DecodedSkybox>>>,
    /// Last known answer of `projected_ground_notes`, for checks that must not read files.
    pub(crate) ground_notes: Mutex<BTreeMap<String, Option<String>>>,
    /// Last answer of `missing_assets`, for the same checks.
    pub(crate) missing_notes: Mutex<Vec<omni_map::MissingAsset>>,
}

impl AssetCatalog {
    /// Discovers local Empires VPKs and `empires.fgd`, falling back cleanly to built-in catalogs.
    pub fn discover() -> Self {
        let game_dir = discover_empires_game_dir();
        let materials = game_dir
            .as_deref()
            .and_then(|dir| MaterialLibrary::open_empires(dir).ok())
            .filter(|lib| !lib.is_empty());
        let models = game_dir
            .as_deref()
            .and_then(|dir| ModelLibrary::open_empires(dir).ok())
            .filter(|lib| !lib.is_empty());
        let fgd = game_dir
            .as_deref()
            .and_then(|dir| FgdCatalog::load_empires(dir).ok())
            .filter(|cat| !cat.is_empty())
            .unwrap_or_else(FgdCatalog::builtin_fallback);
        let banned = BannedModelsConfig::load_default().unwrap_or(BannedModelsConfig {
            foliage_vrad_flags: BTreeMap::new(),
            banned_static_substrings: Vec::new(),
            banned_model_skins: Vec::new(),
        });

        let mut props: Vec<PropCatalogEntry> = if let Some(lib) = &models {
            lib.all_models()
                .iter()
                .filter(|m| !is_non_map_prop_model(m))
                .map(|m| build_prop_entry(m, &banned))
                .collect()
        } else {
            BUILTIN_FALLBACK_PROPS
                .iter()
                .map(|m| build_prop_entry(m, &banned))
                .collect()
        };
        props.sort_by(|a, b| {
            prop_relevance_rank(&a.model)
                .cmp(&prop_relevance_rank(&b.model))
                .then_with(|| {
                    a.model
                        .to_ascii_lowercase()
                        .cmp(&b.model.to_ascii_lowercase())
                })
        });

        let raw_brush_materials: Vec<String> = if let Some(lib) = &materials {
            lib.all_materials()
                .iter()
                .filter(|m| !is_non_brush_material(m))
                .cloned()
                .collect()
        } else {
            BUILTIN_DEV_MATERIALS
                .iter()
                .map(|s| (*s).to_owned())
                .collect()
        };
        let brush_materials = build_building_first_order(raw_brush_materials);

        let mut point_entities: Vec<FgdClassSummary> = fgd
            .search("", usize::MAX)
            .into_iter()
            .filter(|cls| !cls.is_solid)
            .map(|cls| FgdClassSummary {
                classname: cls.classname.clone(),
                is_solid: false,
                description: cls.description.clone(),
            })
            .collect();
        point_entities.sort_by(|a, b| {
            entity_relevance_rank(&a.classname)
                .cmp(&entity_relevance_rank(&b.classname))
                .then_with(|| {
                    a.classname
                        .to_ascii_lowercase()
                        .cmp(&b.classname.to_ascii_lowercase())
                })
        });

        let skyboxes = build_skybox_index(materials.as_ref());

        let check_context = build_check_context(&fgd);
        Self {
            game_dir,
            audio_vfx: OnceLock::new(),
            materials: RwLock::new(materials),
            blend_materials: OnceLock::new(),
            brush_materials,
            custom_roots: RwLock::new(CustomRootState::default()),
            skyboxes: RwLock::new(skyboxes),
            models: RwLock::new(models),
            props,
            point_entities,
            fgd,
            check_context,
            banned,
            mdl_cache: Mutex::new(BTreeMap::new()),
            mesh_cache: Mutex::new(BTreeMap::new()),
            phy_cache: Mutex::new(BTreeMap::new()),
            thumb_cache: Mutex::new(BTreeMap::new()),
            skybox_cache: Mutex::new(BTreeMap::new()),
            ground_notes: Mutex::new(BTreeMap::new()),
            missing_notes: Mutex::new(Vec::new()),
        }
    }

    pub fn has_live_materials(&self) -> bool {
        self.materials.read().ok().is_some_and(|g| g.is_some())
    }

    pub fn has_live_models(&self) -> bool {
        self.models.read().ok().is_some_and(|g| g.is_some())
    }

    pub fn material_count(&self) -> usize {
        self.materials
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(MaterialLibrary::len))
            .unwrap_or(BUILTIN_DEV_MATERIALS.len())
    }

    pub fn prop_count(&self) -> usize {
        self.props.len()
    }

    pub fn entity_class_count(&self) -> usize {
        self.fgd.len()
    }

    pub fn banned_models(&self) -> &BannedModelsConfig {
        &self.banned
    }

    pub fn check_context(&self) -> &CheckContext {
        &self.check_context
    }

    /// Case-insensitive substring search across mounted Empires materials (or built-in dev fallback).
    pub fn search_materials(&self, query: &str, limit: usize) -> Vec<String> {
        let cap = limit.max(1);
        if let Ok(guard) = self.materials.read()
            && let Some(lib) = guard.as_ref()
        {
            return lib.search(query, cap);
        }
        let q = query.trim().replace('\\', "/").to_ascii_lowercase();
        BUILTIN_DEV_MATERIALS
            .iter()
            .filter(|m| q.is_empty() || m.contains(&q))
            .take(cap)
            .map(|s| (*s).to_owned())
            .collect()
    }

    /// Searches brush-suitable materials filtered by `category` in building-first relevance order:
    /// normal building materials (*Concrete, Wall, Wood, Nature, Metal*) show first in `All` while
    /// Source tool/dev shaders (`NODRAW`, `CLIP`, `PLAYER CLIP`, `SKYBOX`, `TRIGGER`) live under
    /// `MaterialCategory::DevTools` (*Special / Tools*) or appear whenever explicitly searched.
    pub fn search_brush_materials(
        &self,
        query: &str,
        category: MaterialCategory,
        limit: usize,
    ) -> Vec<String> {
        let q = query.trim().replace('\\', "/").to_ascii_lowercase();
        let compact_q: String = q
            .chars()
            .filter(|c| !matches!(c, ' ' | '_' | '-'))
            .collect();
        let matches_query = |low: &str| -> bool {
            if q.is_empty() || low.contains(&q) {
                return true;
            }
            if compact_q.is_empty() || compact_q == q {
                return false;
            }
            let compact_m: String = low
                .chars()
                .filter(|c| !matches!(c, ' ' | '_' | '-'))
                .collect();
            compact_m.contains(&compact_q)
        };
        let cap = limit.max(1);
        let allow_non_brush = !q.is_empty() && query_requests_non_brush(&q);
        if allow_non_brush
            && let Ok(guard) = self.materials.read()
            && let Some(lib) = guard.as_ref()
        {
            let mut hits: Vec<&String> = lib
                .all_materials()
                .iter()
                .filter(|m| {
                    let low = m.to_ascii_lowercase();
                    matches_query(&low)
                        && (category == MaterialCategory::All
                            || classify_material_category(&low) == category)
                })
                .collect();
            hits.sort_by(|a, b| {
                material_relevance_rank(a)
                    .cmp(&material_relevance_rank(b))
                    .then_with(|| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()))
            });
            return hits.into_iter().take(cap).cloned().collect();
        }
        if category == MaterialCategory::DevTools {
            let mut hits: Vec<&String> = self
                .brush_materials
                .iter()
                .filter(|m| {
                    let low = m.to_ascii_lowercase();
                    classify_material_category(&low) == MaterialCategory::DevTools
                        && matches_query(&low)
                })
                .collect();
            hits.sort_by(|a, b| {
                tool_priority_rank(a)
                    .cmp(&tool_priority_rank(b))
                    .then_with(|| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()))
            });
            return hits.into_iter().take(cap).cloned().collect();
        }
        if q.is_empty() && category == MaterialCategory::All {
            let mut out = self.matching_custom_brush_materials(matches_query, category, cap);
            for m in self
                .brush_materials
                .iter()
                .filter(|m| !is_source_tool_material(m) && !is_dev_material(m))
            {
                if out.len() >= cap {
                    break;
                }
                if !out.contains(m) {
                    out.push(m.clone());
                }
            }
            return out;
        }
        let mut hits: Vec<&String> = self
            .brush_materials
            .iter()
            .filter(|m| {
                let low = m.to_ascii_lowercase();
                matches_query(&low)
                    && (category == MaterialCategory::All
                        || classify_material_category(&low) == category)
            })
            .collect();
        if !q.is_empty() {
            hits.sort_by(|a, b| {
                let ta = tool_priority_rank(a);
                let tb = tool_priority_rank(b);
                let a_pri = if ta <= 6 {
                    ta
                } else {
                    10 + material_relevance_rank(a)
                };
                let b_pri = if tb <= 6 {
                    tb
                } else {
                    10 + material_relevance_rank(b)
                };
                a_pri
                    .cmp(&b_pri)
                    .then_with(|| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()))
            });
        }
        let mut out = self.matching_custom_brush_materials(matches_query, category, cap);
        for m in hits {
            if out.len() >= cap {
                break;
            }
            if !out.contains(m) {
                out.push(m.clone());
            }
        }
        out
    }

    fn matching_custom_brush_materials(
        &self,
        matches_query: impl Fn(&str) -> bool,
        category: MaterialCategory,
        cap: usize,
    ) -> Vec<String> {
        let Ok(guard) = self.custom_roots.read() else {
            return Vec::new();
        };
        guard
            .brush_materials
            .iter()
            .filter(|m| {
                matches_query(m)
                    && (category == MaterialCategory::All
                        || classify_material_category(m) == category)
            })
            .take(cap)
            .cloned()
            .collect()
    }

    /// Lists Empires `.mdl` props filtered by substring `query`, `category`, and static-ban status.
    pub fn list_props(
        &self,
        query: &str,
        category: PropCategory,
        include_static_banned: bool,
        limit: usize,
    ) -> Vec<PropCatalogEntry> {
        let q = query.trim().replace('\\', "/").to_ascii_lowercase();
        let cap = limit.max(1);
        self.props
            .iter()
            .filter(|p| {
                (include_static_banned || !p.static_banned)
                    && (category == PropCategory::All || p.category == category)
                    && (q.is_empty()
                        || p.label.to_ascii_lowercase().contains(&q)
                        || p.model.to_ascii_lowercase().contains(&q))
            })
            .take(cap)
            .cloned()
            .collect()
    }

    /// Reads VMT render hints (`$alphatest`, `$translucent`, `$nocull`, `$color`, base texture).
    pub fn load_vmt_hints(&self, material: &str) -> Option<VmtRenderHints> {
        self.materials
            .read()
            .ok()?
            .as_ref()?
            .read_vmt_hints(material)
            .ok()
    }

    /// Decodes a material's `$basetexture` VTF into RGBA8 if available in mounted Empires VPKs/files.
    pub fn load_texture_rgba(&self, material: &str) -> Option<SessionTexture> {
        let decoded = self
            .materials
            .read()
            .ok()?
            .as_ref()?
            .load_rgba(material)
            .ok()?;
        Some(SessionTexture {
            material: decoded.material,
            width: decoded.width,
            height: decoded.height,
            rgba8: decoded.rgba8,
        })
    }

    /// Decodes & caches a lightweight `max_dim × max_dim` RGBA8 thumbnail for UI material browsers.
    pub fn load_texture_thumbnail(&self, material: &str, max_dim: u32) -> Option<SessionTexture> {
        let key = format!(
            "{}@{max_dim}",
            material.replace('\\', "/").to_ascii_lowercase()
        );
        if let Ok(guard) = self.thumb_cache.lock()
            && let Some(cached) = guard.get(&key)
        {
            return cached.clone();
        }
        let thumb = self
            .load_picker_texture(material)
            .map(|tex| downsample_rgba_thumbnail(&tex, max_dim));
        if let Ok(mut guard) = self.thumb_cache.lock() {
            if guard.len() > 512 {
                guard.clear();
            }
            guard.insert(key, thumb.clone());
        }
        thumb
    }

    /// Searches placeable `@PointClass`/`@SolidClass` entity definitions by substring.
    pub fn search_entity_classes(&self, query: &str, limit: usize) -> Vec<FgdClassSummary> {
        self.fgd
            .search(query, limit)
            .into_iter()
            .map(|cls| FgdClassSummary {
                classname: cls.classname.clone(),
                is_solid: cls.is_solid,
                description: cls.description.clone(),
            })
            .collect()
    }

    /// Searches `@PointClass` entity definitions filtered by `EntityCategory` in Empires-first
    /// relevance order, hiding HL2 singleplayer AI/NPC junk unless explicitly searched.
    pub fn search_point_entities(
        &self,
        query: &str,
        category: EntityCategory,
        limit: usize,
    ) -> Vec<FgdClassSummary> {
        let q = query.trim().to_ascii_lowercase();
        let cap = limit.max(1);
        let allow_hl2 = !q.is_empty() && query_requests_hl2_entity(&q);
        self.point_entities
            .iter()
            .filter(|cls| {
                (allow_hl2 || !is_hl2_singleplayer_entity(&cls.classname))
                    && (category == EntityCategory::All
                        || classify_entity_category(&cls.classname) == category)
                    && (q.is_empty()
                        || cls.classname.to_ascii_lowercase().contains(&q)
                        || cls.description.to_ascii_lowercase().contains(&q))
            })
            .take(cap)
            .cloned()
            .collect()
    }

    /// Lists available complete 6-face Source skybox names (custom skies first, then `empsky_*`, `sky_day*`, ...).
    pub fn list_skyboxes(&self) -> Vec<String> {
        self.skyboxes
            .read()
            .map(|idx| idx.list.clone())
            .unwrap_or_default()
    }

    /// Loads and caches all 6 uniform RGBA8 faces of `skyname` from mounted Empires/HL2 VPKs or custom roots.
    pub fn load_skybox_cubemap(&self, skyname: &str) -> Option<DecodedSkybox> {
        let key = skyname.trim().to_ascii_lowercase();
        if key.is_empty() {
            return None;
        }
        if let Ok(guard) = self.skybox_cache.lock()
            && let Some(cached) = guard.get(&key)
        {
            return cached.clone();
        }
        let loaded = self
            .materials
            .read()
            .ok()
            .and_then(|g| g.as_ref()?.load_skybox_cubemap(&key).ok());
        if let Ok(mut guard) = self.skybox_cache.lock() {
            guard.insert(key, loaded.clone());
        }
        loaded
    }

    /// Returns full metadata + curated Essential Card fields (`<= 5`) for an entity class.
    pub fn fgd_class(&self, classname: &str) -> Option<FgdClassInfo> {
        let cls = self.fgd.get(classname)?;
        let essential_fields = self.fgd.essential_fields(&cls.classname);
        Some(to_class_info(cls, essential_fields))
    }
}

fn to_class_info(cls: &FgdClass, essential_fields: Vec<FgdProperty>) -> FgdClassInfo {
    FgdClassInfo {
        classname: cls.classname.clone(),
        is_solid: cls.is_solid,
        description: cls.description.clone(),
        studio_model: cls.studio_model.clone(),
        color: cls.color,
        size: cls.size,
        essential_fields,
        properties: cls.properties.clone(),
        spawnflags: cls.spawnflags.clone(),
        inputs: cls.inputs.clone(),
        outputs: cls.outputs.clone(),
        helpers: cls.helpers.clone(),
    }
}
