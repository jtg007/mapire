//! Process-wide Empires [`AssetCatalog`] instance and its reload after a game folder change.

use std::sync::RwLock;

use crate::assets::AssetCatalog;

static GLOBAL_CATALOG: RwLock<Option<&'static AssetCatalog>> = RwLock::new(None);

/// Returns a lazily initialized process-wide Empires `AssetCatalog`.
pub fn global_asset_catalog() -> &'static AssetCatalog {
    if let Some(cat) = *GLOBAL_CATALOG.read().unwrap_or_else(|e| e.into_inner()) {
        return cat;
    }
    // Discovery runs under the write lock so parallel first callers share one VPK scan.
    let mut slot = GLOBAL_CATALOG.write().unwrap_or_else(|e| e.into_inner());
    slot.get_or_insert_with(|| Box::leak(Box::new(AssetCatalog::discover())))
}

/// Rescans the Empires install after the user picked another game folder, keeping the custom
/// skybox and project asset folders that are mounted right now.
///
/// Call off the UI thread. The previous catalog is leaked on purpose: other threads may still
/// hold its `&'static` reference, and this only happens on an explicit settings change.
pub fn reload_global_asset_catalog() -> &'static AssetCatalog {
    let previous = *GLOBAL_CATALOG.read().unwrap_or_else(|e| e.into_inner());
    let fresh: &'static AssetCatalog = Box::leak(Box::new(AssetCatalog::discover()));
    if let Some(previous) = previous {
        let (skyboxes, project) = {
            let roots = previous
                .custom_roots
                .read()
                .unwrap_or_else(|e| e.into_inner());
            (roots.skybox_roots.clone(), roots.project_asset_root.clone())
        };
        for root in skyboxes {
            fresh.register_custom_skybox_root(root);
        }
        fresh.set_project_custom_asset_root(project);
    }
    *GLOBAL_CATALOG.write().unwrap_or_else(|e| e.into_inner()) = Some(fresh);
    fresh
}
