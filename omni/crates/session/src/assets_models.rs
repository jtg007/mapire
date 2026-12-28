//! StudioMDL header inspection, entity model resolution, and LOD0 mesh caching for [`AssetCatalog`].

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{CheckContext, Map, PhyConvexHull, PhyModelHulls};
use omni_source::{MdlHeaderInfo, RawPhyModel};

use crate::assets::{AssetCatalog, SessionModelMesh, SessionModelSubmesh};

impl AssetCatalog {
    /// Lazily parses & caches a Source StudioMDL `.mdl` header for bounds/skins/`$staticprop` checks.
    pub fn inspect_model(&self, model: &str) -> Option<MdlHeaderInfo> {
        let key = model
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        if let Ok(guard) = self.mdl_cache.lock()
            && let Some(cached) = guard.get(&key)
        {
            return cached.clone();
        }
        let parsed = self
            .models
            .read()
            .ok()
            .and_then(|g| g.as_ref()?.inspect_model(model).ok());
        if let Ok(mut guard) = self.mdl_cache.lock() {
            if guard.len() > 256 {
                guard.clear();
            }
            guard.insert(key, parsed.clone());
        }
        parsed
    }

    /// Resolves the `.mdl` path for an entity from its explicit `model` keyvalue or `empires.fgd`
    /// `studio("...")` definition (ignoring inline BSP brush `*N` models).
    pub fn resolve_entity_model_path(
        &self,
        classname: &str,
        properties: &BTreeMap<String, String>,
    ) -> Option<String> {
        if let Some(raw) = properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("model"))
            .map(|(_, v)| v.trim().trim_matches('"'))
            && !raw.is_empty()
            && !raw.starts_with('*')
            && raw.to_ascii_lowercase().ends_with(".mdl")
        {
            return Some(
                raw.replace('\\', "/")
                    .trim_start_matches('/')
                    .to_ascii_lowercase(),
            );
        }
        // Images are drawn on their surface; the FGD only names an editor helper model for them.
        if ["info_overlay", "infodecal", "info_projecteddecal"]
            .iter()
            .any(|c| classname.eq_ignore_ascii_case(c))
        {
            return None;
        }
        let studio = self.fgd.get(classname)?.studio_model.as_deref()?;
        let clean = studio
            .trim()
            .trim_matches('"')
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        if clean.ends_with(".mdl") {
            Some(clean)
        } else {
            None
        }
    }

    /// Lazily parses & caches full LOD0 StudioMDL geometry + resolved VMT render hints for `model`.
    pub fn load_model_mesh(&self, model: &str, skin: i32) -> Option<SessionModelMesh> {
        let norm = model
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        let skin_i = skin.max(0);
        let key = (norm.clone(), skin_i);
        if let Ok(guard) = self.mesh_cache.lock()
            && let Some(cached) = guard.get(&key)
        {
            return cached.clone();
        }

        let parsed = self
            .models
            .read()
            .ok()
            .and_then(|g| g.as_ref()?.load_mesh(&norm, skin_i).ok())
            .map(|mdl| {
                let mats_guard = self.materials.read().ok();
                let mats_opt = mats_guard.as_deref().and_then(Option::as_ref);
                let submeshes = mdl
                    .submeshes
                    .into_iter()
                    .map(|sub| {
                        let resolved_mat = mats_opt
                            .and_then(|mats| mats.resolve_first_material(&sub.material_candidates))
                            .or_else(|| sub.material_candidates.first().cloned())
                            .unwrap_or(sub.texture_name);
                        let hints = mats_opt
                            .and_then(|mats| mats.read_vmt_hints(&resolved_mat).ok())
                            .unwrap_or_default();
                        SessionModelSubmesh {
                            vertices: sub.vertices,
                            indices: sub.indices,
                            material: resolved_mat,
                            alpha_test: hints.alpha_test,
                            translucent: hints.translucent,
                            no_cull: hints.no_cull,
                            unlit: hints.unlit,
                            tint_rgb: hints.tint_rgb,
                        }
                    })
                    .collect();
                SessionModelMesh {
                    model_path: mdl.model_path,
                    skin: mdl.skin,
                    submeshes,
                    bounds_min: mdl.bounds_min,
                    bounds_max: mdl.bounds_max,
                }
            });

        if let Ok(mut guard) = self.mesh_cache.lock() {
            if guard.len() > 256 {
                guard.clear();
            }
            guard.insert(key, parsed.clone());
        }
        parsed
    }

    /// Pure in-memory lookup in `phy_cache` with zero disk/VPK I/O.
    /// Returns `None` if uncached (or invalid key), `Some(None)` if negative-cached, or `Some(Some(hulls))`.
    pub fn try_get_cached_model_phy(&self, model: &str) -> Option<Option<PhyModelHulls>> {
        let norm = normalize_phy_model_key(model)?;
        self.phy_cache
            .lock()
            .ok()
            .and_then(|guard| guard.get(&norm).cloned())
    }

    /// Lazily parses & caches read-only IVP `.phy` convex collision hulls for `model`.
    pub fn load_model_phy(&self, model: &str) -> Option<PhyModelHulls> {
        let norm = normalize_phy_model_key(model)?;
        if let Ok(guard) = self.phy_cache.lock()
            && let Some(cached) = guard.get(&norm)
        {
            return cached.clone();
        }
        let parsed = self
            .models
            .read()
            .ok()
            .and_then(|g| g.as_ref()?.load_model_phy(&norm))
            .map(convert_raw_phy_model);
        if let Ok(mut guard) = self.phy_cache.lock() {
            if guard.len() > 2048 {
                guard.clear();
            }
            guard.insert(norm, parsed.clone());
        }
        parsed
    }

    /// Clones this catalog's FGD [`CheckContext`] and populates `model_phy_hulls` lazily
    /// for all solid `prop_static` models referenced in `map`.
    pub fn build_check_context_for_map(&self, map: &Map) -> CheckContext {
        let mut ctx = self.check_context().clone();
        ctx.model_phy_hulls = self.collect_map_phy_hulls(map);
        ctx.projected_ground = self.projected_ground_notes(map);
        if let Ok(mut known) = self.ground_notes.lock() {
            known.clone_from(&ctx.projected_ground);
        }
        ctx.knows_all_classes = self.knows_all_classes();
        ctx.missing_assets = self.missing_assets(map, None);
        if let Ok(mut known) = self.missing_notes.lock() {
            known.clone_from(&ctx.missing_assets);
        }
        ctx
    }

    /// Zero-I/O cache snapshot of [`CheckContext`] for UI-thread checks.
    /// Returns `(context, uncached_model_paths)` for background streaming via `AssetStreamer`.
    pub fn build_cached_check_context_for_map(&self, map: &Map) -> (CheckContext, Vec<String>) {
        let mut ctx = self.check_context().clone();
        let (hulls, missing) = self.collect_cached_map_phy_hulls(map);
        ctx.model_phy_hulls = hulls;
        if let Ok(known) = self.ground_notes.lock() {
            ctx.projected_ground.clone_from(&known);
        }
        ctx.knows_all_classes = self.knows_all_classes();
        ctx.missing_assets = self.known_missing_assets(map);
        (ctx, missing)
    }

    /// Zero-I/O snapshot of cached `.phy` hulls for all solid `prop_static` models in `map`.
    /// Returns `(cached_hulls, uncached_model_paths)`.
    pub fn collect_cached_map_phy_hulls(
        &self,
        map: &Map,
    ) -> (BTreeMap<String, PhyModelHulls>, Vec<String>) {
        let (mut resolved, mut missing) = (BTreeMap::new(), Vec::new());
        for norm in collect_solid_prop_model_keys(map) {
            match self.try_get_cached_model_phy(&norm) {
                Some(Some(hulls)) => {
                    resolved.insert(norm, hulls);
                }
                Some(None) => {}
                None => missing.push(norm),
            }
        }
        (resolved, missing)
    }

    /// Returns resolved `.phy` convex hulls keyed by normalized model path for every solid
    /// `prop_static` referenced in `map` (skipping empty/inline `*N` models and `solid == "0"`).
    pub fn collect_map_phy_hulls(&self, map: &Map) -> BTreeMap<String, PhyModelHulls> {
        self.collect_phy_hulls_for_classes(map, &["prop_static"])
    }

    /// Returns resolved `.phy` convex hulls for all solid `prop_static`, `prop_dynamic`, and
    /// `prop_dynamic_override` entities in `map` (skipping empty/`*N` models and `solid == "0"`).
    pub fn collect_map_all_prop_phy_hulls(&self, map: &Map) -> BTreeMap<String, PhyModelHulls> {
        self.collect_phy_hulls_for_classes(
            map,
            &["prop_static", "prop_dynamic", "prop_dynamic_override"],
        )
    }

    fn collect_phy_hulls_for_classes(
        &self,
        map: &Map,
        classes: &[&str],
    ) -> BTreeMap<String, PhyModelHulls> {
        let mut resolved = BTreeMap::new();
        for norm in collect_solid_prop_model_keys_for(map, classes) {
            if let Some(hulls) = self.load_model_phy(&norm) {
                resolved.insert(norm, hulls);
            }
        }
        resolved
    }
}

fn collect_solid_prop_model_keys(map: &Map) -> Vec<String> {
    collect_solid_prop_model_keys_for(map, &["prop_static"])
}

fn collect_solid_prop_model_keys_for(map: &Map, classes: &[&str]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut keys = Vec::new();
    for ent in &map.entities {
        if !classes
            .iter()
            .any(|cls| ent.classname.eq_ignore_ascii_case(cls))
        {
            continue;
        }
        let solid = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("solid"))
            .map(|(_, v)| v.trim());
        if solid == Some("0") {
            continue;
        }
        let Some(raw_model) = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("model"))
            .map(|(_, v)| v.as_str())
        else {
            continue;
        };
        let Some(norm) = normalize_phy_model_key(raw_model) else {
            continue;
        };
        if seen.insert(norm.clone()) {
            keys.push(norm);
        }
    }
    keys
}

fn normalize_phy_model_key(model: &str) -> Option<String> {
    let norm = model
        .trim()
        .trim_matches('"')
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    if norm.is_empty() || norm.starts_with('*') {
        None
    } else {
        Some(norm)
    }
}

fn convert_raw_phy_model(raw: RawPhyModel) -> PhyModelHulls {
    PhyModelHulls {
        hulls: raw
            .hulls
            .into_iter()
            .map(|h| PhyConvexHull {
                vertices: h.vertices,
                triangles: h.triangles,
            })
            .collect(),
        surfaceprop: raw.surfaceprop,
        concave: raw.concave,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_map::Entity;

    #[test]
    fn collect_solid_prop_keys_includes_prop_dynamic_variants() {
        let mut map = Map::new();
        for (id, cls, model, solid) in [
            ("e1", "prop_static", "models/props/static_box.mdl", "6"),
            ("e2", "prop_dynamic", "models/props/dyn_door.mdl", "6"),
            (
                "e3",
                "prop_dynamic_override",
                "models/props/dyn_override.mdl",
                "6",
            ),
            ("e4", "prop_dynamic", "models/props/nonsolid.mdl", "0"),
        ] {
            let mut props = BTreeMap::new();
            props.insert("model".to_owned(), model.to_owned());
            props.insert("solid".to_owned(), solid.to_owned());
            map.entities.push(Entity {
                id: id.to_owned(),
                name: None,
                classname: cls.to_owned(),
                properties: props,
                blocks: Vec::new(),
                connections: Vec::new(),
                visgroup_ids: Vec::new(),
                vmf_entity_id: None,
                editor_meta: Default::default(),
            });
        }
        let static_only = collect_solid_prop_model_keys(&map);
        assert_eq!(static_only, vec!["models/props/static_box.mdl"]);
        let all_props = collect_solid_prop_model_keys_for(
            &map,
            &["prop_static", "prop_dynamic", "prop_dynamic_override"],
        );
        assert_eq!(
            all_props,
            vec![
                "models/props/static_box.mdl",
                "models/props/dyn_door.mdl",
                "models/props/dyn_override.mdl",
            ]
        );
    }
}
