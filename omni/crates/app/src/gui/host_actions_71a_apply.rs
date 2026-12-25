//! Outcome application, atomic session commits, PBR image loading, and cross-platform
//! `studiomdl++` / `studiomdl` detection helpers for Paket 7.1a background workers.

use std::fs;
use std::path::Path;

use omni_session::{
    BlockoutSealerMode, BrushImageInput, Command, HotReloadMprefabCmd, PlaceMprefabCmd,
    ReplaceBlockoutCmd, StagedMprefabInfo,
};

use crate::gui::host_actions_71a_workers::Task71aOutcome;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub(crate) fn apply_71a_outcome(&mut self, msg: Task71aOutcome) {
        match msg {
            Task71aOutcome::LibraryScanned {
                entries,
                stale,
                studiomdl_label,
                auto_select,
            } => {
                let st = &mut self.ui_state.studio_42b.assets_71a;
                let n = entries.len();
                let sn = stale.len();
                st.initial_scan_done = true;
                st.studiomdl_label = studiomdl_label;
                st.studiomdl_checked = true;
                st.library_entries = entries;
                st.stale_hits = stale;
                if auto_select.is_some() || st.selected_mprefab.is_none_or(|i| i >= n) {
                    st.selected_mprefab = (n > 0).then_some(0);
                }
                self.finish_71a_ok(
                    format!("{n} .mprefab gefunden ({sn} veraltet)"),
                    format!("Found {n} .mprefab bundle(s) ({sn} stale)"),
                );
            }
            Task71aOutcome::MprefabStagedForPlace { result } => match result {
                Ok(staged) => self.commit_placed_mprefab_71a(staged),
                Err(e) => self.finish_71a_err("PlaceMprefab", e),
            },
            Task71aOutcome::MprefabStagedForReplace {
                block_ids,
                mode,
                inset_hu,
                yaw_deg,
                scale,
                result,
            } => match result {
                Ok(staged) => self.commit_replaced_blockout_71a(
                    staged, block_ids, mode, inset_hu, yaw_deg, scale,
                ),
                Err(e) => self.finish_71a_err("ReplaceBlockout", e),
            },
            Task71aOutcome::MprefabStagedForHotReload { result } => match result {
                Ok(list) => self.commit_hot_reload_71a(list),
                Err(e) => self.finish_71a_err("HotReload", e),
            },
            Task71aOutcome::BlockoutExportedGlb { result } => match result {
                Ok((path, brushes, hulls, warnings)) => {
                    self.ui_state.studio_42b.assets_71a.last_exported_glb = Some(path.clone());
                    self.ui_state.studio_42b.assets_71a.glb_path = Some(path.clone());
                    for w in &warnings {
                        self.ui_state
                            .compile_log
                            .push(format!("ExportGlb warning: {w}"));
                    }
                    let suffix = if warnings.is_empty() {
                        String::new()
                    } else {
                        format!(" | ! {}", warnings.join("; "))
                    };
                    self.finish_71a_ok(
                        format!(
                            ".glb exportiert ({brushes} Brushes, {hulls} UCX_*) -> {}{suffix}",
                            path.display()
                        ),
                        format!(
                            "Exported .glb ({brushes} brushes, {hulls} UCX_*) -> {}{suffix}",
                            path.display()
                        ),
                    );
                }
                Err(e) => self.finish_71a_err("ExportGlb", e),
            },
            Task71aOutcome::GlbInspected { result } => match result {
                Ok(rep) => {
                    let ok = rep.collision_ok();
                    let id = rep.suggested_asset_id.clone();
                    self.ui_state.studio_42b.assets_71a.glb_inspection = Some(rep);
                    if ok {
                        self.finish_71a_ok(
                            format!("VPhysics OK fuer `{id}`"),
                            format!("VPhysics OK for `{id}`"),
                        );
                    } else {
                        self.finish_71a_err(
                            "InspectGlb",
                            format!("collision validation failed for `{id}`"),
                        );
                    }
                }
                Err(e) => self.finish_71a_err("InspectGlb", e),
            },
            Task71aOutcome::GlbCompiled { result } => match result {
                Ok(compiled) => {
                    let id = compiled.staged.asset_id.clone();
                    let hit = compiled.cache_hit;
                    self.ui_state.studio_42b.assets_71a.last_compiled_glb = Some(compiled);
                    self.invalidate_live_asset_caches_71a();
                    self.finish_71a_ok(
                        format!("Kompiliert: `{id}` (cache_hit={hit})"),
                        format!("Compiled `{id}` (cache_hit={hit})"),
                    );
                }
                Err(e) => self.finish_71a_err("CompileGlb", e),
            },
            Task71aOutcome::PbrBuilt { result } => match result {
                Ok(res) => {
                    let mat = res
                        .vmt_relpath
                        .replace('\\', "/")
                        .strip_prefix("materials/")
                        .unwrap_or(&res.vmt_relpath)
                        .strip_suffix(".vmt")
                        .unwrap_or(&res.vmt_relpath)
                        .to_ascii_lowercase();
                    self.ui_state.studio_42b.assets_71a.last_built_pbr_material = Some(mat.clone());
                    self.ui_state.active_material = mat.clone();
                    self.invalidate_live_asset_caches_71a();
                    self.finish_71a_ok(
                        format!(
                            "PBR-Material gebaut: `{mat}` ({}x{})",
                            res.width, res.height
                        ),
                        format!("Built PBR material `{mat}` ({}x{})", res.width, res.height),
                    );
                }
                Err(e) => self.finish_71a_err("PBR", e),
            },
            Task71aOutcome::Task71b(out) => self.apply_71b_outcome(out),
        }
    }

    fn commit_placed_mprefab_71a(&mut self, staged: StagedMprefabInfo) {
        let yaw_deg = self.ui_state.studio_42b.assets_71a.place_yaw_deg;
        let scale = self
            .ui_state
            .studio_42b
            .assets_71a
            .place_scale
            .clamp(0.1, 10.0);
        let id = staged.asset_id.clone();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let origin = self.resolve_placement_origin_71a(sess.map());
            sess.apply(&[Command::PlaceMprefab(Box::new(PlaceMprefabCmd {
                manifest: staged.manifest,
                source_sha256: staged.source_sha256,
                origin,
                yaw_deg,
                scale,
                emit_vis_blockers: true,
                emit_zones: true,
                bundle_path_hint: staged.bundle_path.to_string_lossy().into_owned(),
            }))])
            .map(|o| o.created_ids.len())
        };
        match res {
            Ok(n) => {
                self.invalidate_live_asset_caches_71a();
                self.finish_71a_ok(
                    format!("`{id}` platziert ({n} Objekte)"),
                    format!("Placed `{id}` ({n} items)"),
                );
            }
            Err(e) => self.finish_71a_err("PlaceMprefab", e),
        }
    }

    fn commit_replaced_blockout_71a(
        &mut self,
        staged: StagedMprefabInfo,
        block_ids: Vec<String>,
        mode: BlockoutSealerMode,
        inset_hu: f64,
        yaw_deg: f64,
        scale: f64,
    ) {
        let id = staged.asset_id.clone();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::ReplaceBlockoutWithMprefab(Box::new(
                ReplaceBlockoutCmd {
                    block_ids,
                    manifest: staged.manifest,
                    source_sha256: staged.source_sha256,
                    mode,
                    inset_hu,
                    yaw_deg,
                    scale,
                    emit_zones: true,
                    bundle_path_hint: staged.bundle_path.to_string_lossy().into_owned(),
                    anchor_override: None,
                },
            ))])
            .map(|o| (o.created_ids.len(), o.deleted_ids.len()))
        };
        match res {
            Ok((c, d)) => {
                self.invalidate_live_asset_caches_71a();
                self.finish_71a_ok(
                    format!("Blockout ersetzt durch `{id}` (+{c}, -{d})"),
                    format!("Replaced blockout with `{id}` (+{c}, -{d})"),
                );
            }
            Err(e) => self.finish_71a_err("ReplaceBlockout", e),
        }
    }

    fn commit_hot_reload_71a(&mut self, staged_list: Vec<StagedMprefabInfo>) {
        let count = staged_list.len();
        let reloaded_ids: Vec<String> = staged_list.iter().map(|s| s.asset_id.clone()).collect();
        let cmds: Vec<Command> = staged_list
            .into_iter()
            .map(|s| {
                Command::HotReloadMprefab(Box::new(HotReloadMprefabCmd {
                    manifest: s.manifest,
                    new_source_sha256: s.source_sha256,
                    bundle_path_hint: s.bundle_path.to_string_lossy().into_owned(),
                    sync_vis_and_zones: true,
                }))
            })
            .collect();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&cmds).map(|o| o.modified_ids.len())
        };
        match res {
            Ok(m) => {
                self.ui_state
                    .studio_42b
                    .assets_71a
                    .stale_hits
                    .retain(|h| !reloaded_ids.iter().any(|id| id == &h.asset_id));
                self.invalidate_live_asset_caches_71a();
                self.finish_71a_ok(
                    format!("Hot-Reload abgeschlossen ({count} Assets, {m} aktualisiert)"),
                    format!("Hot-reloaded {count} asset(s) ({m} updated)"),
                );
            }
            Err(e) => self.finish_71a_err("HotReload", e),
        }
    }
}

pub(crate) fn read_brush_image(path: &Path) -> Result<BrushImageInput, String> {
    let bytes = fs::read(path).map_err(|e| format!("read `{}` failed: {e}", path.display()))?;
    let ext_hint = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    Ok(BrushImageInput { bytes, ext_hint })
}
