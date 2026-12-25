//! Paket 7.1b off-lock worker launchers and atomic session commits for Propper++ Brush ->
//! `prop_static` bake/unbake and True-Scale `.mdl` + `.phy` rebaking.
//!
//! Lock discipline: short `Session` lock strictly for snapshotting inputs and committing
//! undoable `Command`s; all disk I/O and `studiomdl++` execution run off-lock on worker threads.

use std::collections::BTreeSet;
use std::sync::mpsc;
use std::thread;

use omni_session::{
    ApplyScaledPropBakeCmd, BakeBrushesToPropCmd, Block, Command, Entity, PROPPER_ID_KEY,
    PropperBakeResult, PropperSourceBackup, ScalePropBakeResult, Session, UnbakePropToBrushesCmd,
    bake_all_pending_scaled_props_offlock, bake_brushes_to_prop_offlock, bake_scaled_prop_offlock,
    collect_scaled_prop_candidates, discover_empires_game_dir, is_identity_prop_scale,
    load_propper_backup_for_entity, validate_prop_scale,
};

use crate::gui::assets_71b_tab::{prop_ci, selected_scale_prop_info};
use crate::gui::host_actions_71a::resolve_selected_block_ids_71a;
use crate::gui::host_actions_71a_workers::Task71aOutcome;
use crate::gui::workspace_host::StudioHost;

/// Completed payload from an off-lock Paket 7.1b background worker.
pub(crate) enum Task71bOutcome {
    BrushesBakedToProp {
        block_ids: Vec<String>,
        result: Result<PropperBakeResult, String>,
    },
    PropBackupLoaded {
        entity_id: String,
        result: Result<PropperSourceBackup, String>,
    },
    SinglePropScaled {
        entity_id: String,
        result: Result<ScalePropBakeResult, String>,
    },
    AllPropsScaled {
        result: Result<Vec<(Vec<String>, ScalePropBakeResult)>, String>,
    },
}

impl StudioHost {
    /// Snapshots selected brushes under a short lock and compiles them via Propper++ off-lock.
    pub(crate) fn spawn_bake_brushes_to_prop_71b(&mut self) {
        if self.worker_71a.is_some() {
            return;
        }
        let (block_ids, blocks, staging_root) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let (ids, blks) = snapshot_selected_blocks_71b(&sess);
            (ids, blks, sess.asset_staging_root())
        };
        if blocks.is_empty() {
            return self.finish_71a_err("Propper++", "no blocks/brushes selected");
        }
        let st = &self.ui_state.studio_42b.assets_71a;
        let prop_name = st.propper_name.clone();
        let surfaceprop = st.propper_surfaceprop.clone();
        let collision_mode = st.propper_collision_mode;
        let game_dir = discover_empires_game_dir();
        let count = blocks.len();

        self.set_71a_running(
            format!("Propper++: backe {count} Brushes"),
            format!("Propper++: baking {count} brushes"),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71b-propper-bake".to_owned())
            .spawn(move || {
                let result = bake_brushes_to_prop_offlock(
                    blocks,
                    &prop_name,
                    &surfaceprop,
                    collision_mode,
                    &staging_root,
                    game_dir.as_deref(),
                );
                let _ = tx.send(Task71aOutcome::Task71b(
                    Task71bOutcome::BrushesBakedToProp { block_ids, result },
                ));
            });
        self.track_71a_worker(spawn, rx, "PropperBake");
    }

    /// Reads the selected Propper++ backup JSON off-lock and restores editable brushes atomically.
    pub(crate) fn spawn_unbake_prop_to_brushes_71b(&mut self) {
        if self.worker_71a.is_some() {
            return;
        }
        let (maybe_ent, staging_root) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                selected_propper_entity_71b(&sess),
                sess.asset_staging_root(),
            )
        };
        let Some(ent) = maybe_ent else {
            return self.finish_71a_err("Propper++", "no Propper++ prop_static selected");
        };
        let entity_id = ent.id.clone();
        self.set_71a_running(
            format!("Propper++: lade Backup für `{entity_id}`"),
            format!("Propper++: loading backup for `{entity_id}`"),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71b-propper-unbake".to_owned())
            .spawn(move || {
                let result = load_propper_backup_for_entity(&staging_root, &ent);
                let _ = tx.send(Task71aOutcome::Task71b(Task71bOutcome::PropBackupLoaded {
                    entity_id,
                    result,
                }));
            });
        self.track_71a_worker(spawn, rx, "PropperUnbake");
    }

    /// Bakes a True-Scale `.mdl`+`.phy` variant for the selected `prop_static` off-lock.
    pub(crate) fn spawn_bake_selected_prop_scale_71b(&mut self) {
        if self.worker_71a.is_some() {
            return;
        }
        let raw_scale = self.ui_state.studio_42b.assets_71a.scale_target;
        let q_scale = match validate_prop_scale(raw_scale, false) {
            Ok(q) => q,
            Err(msg) => return self.finish_71a_err("TrueScale", msg),
        };
        if is_identity_prop_scale(q_scale) {
            return self
                .finish_71a_err("TrueScale", "scale 1.00 requires no rebake; use 1:1 Reset");
        }
        let (maybe_prop, staging_root) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (selected_scale_prop_info(&sess), sess.asset_staging_root())
        };
        let Some(info) = maybe_prop else {
            return self.finish_71a_err("TrueScale", "no prop_static with .mdl selected");
        };
        let game_dir = discover_empires_game_dir();
        let entity_id = info.entity_id;
        let canonical_model = info.canonical_model;
        let origin_kind = info.origin_kind;
        self.ui_state.studio_42b.assets_71a.scale_target = q_scale;

        self.set_71a_running(
            format!("True-Scale: backe `{entity_id}` ({q_scale:.2}x)"),
            format!("True-Scale: baking `{entity_id}` ({q_scale:.2}x)"),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71b-scale-bake".to_owned())
            .spawn(move || {
                let result = bake_scaled_prop_offlock(
                    &canonical_model,
                    q_scale,
                    origin_kind,
                    &staging_root,
                    None,
                    game_dir.as_deref(),
                );
                let _ = tx.send(Task71aOutcome::Task71b(Task71bOutcome::SinglePropScaled {
                    entity_id,
                    result,
                }));
            });
        self.track_71a_worker(spawn, rx, "ScaleBake");
    }

    /// Instantaneously restores the selected `prop_static` back to its canonical 1:1 `.mdl`.
    pub(crate) fn exec_reset_selected_prop_scale_71b(&mut self) {
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let Some(info) = selected_scale_prop_info(&sess) else {
                return self.finish_71a_err("TrueScale", "no prop_static with .mdl selected");
            };
            let has_phy = sess
                .map()
                .entities
                .iter()
                .find(|e| e.id == info.entity_id)
                .and_then(|e| prop_ci(e, "solid"))
                .is_none_or(|v| v != "0");
            let id = info.entity_id.clone();
            let src = info.canonical_model.clone();
            sess.apply(&[Command::ApplyScaledPropBake(Box::new(
                ApplyScaledPropBakeCmd {
                    entity_ids: vec![info.entity_id],
                    source_model: src.clone(),
                    baked_model: src.clone(),
                    scale: 1.0,
                    cache_key: String::new(),
                    is_foliage: false,
                    has_phy,
                },
            ))])
            .map(|_| (id, src))
        };
        match res {
            Ok((id, src)) => {
                self.ui_state.studio_42b.assets_71a.scale_target = 1.0;
                self.ui_state.studio_42b.assets_71a.last_scaled_model = None;
                self.finish_71a_ok(
                    format!("`{id}` auf 1:1 zurückgesetzt (`{src}`)"),
                    format!("Reset `{id}` to 1:1 (`{src}`)"),
                );
            }
            Err(e) => self.finish_71a_err("TrueScale", e),
        }
    }

    /// Deduplicates and bakes all pending scaled `prop_static` entities in the map off-lock.
    pub(crate) fn spawn_bake_all_scaled_props_71b(&mut self) {
        if self.worker_71a.is_some() {
            return;
        }
        let (map_snap, staging_root) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (sess.map().clone(), sess.asset_staging_root())
        };
        let pending_n = collect_scaled_prop_candidates(&map_snap).len();
        if pending_n == 0 {
            return self.finish_71a_err("TrueScale", "no unbaked scaled prop_static in map");
        }
        let game_dir = discover_empires_game_dir();
        self.set_71a_running(
            format!("True-Scale: backe {pending_n} skalierte Props"),
            format!("True-Scale: baking {pending_n} scaled props"),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71b-scale-batch".to_owned())
            .spawn(move || {
                let result = bake_all_pending_scaled_props_offlock(
                    &map_snap,
                    &staging_root,
                    None,
                    game_dir.as_deref(),
                );
                let _ = tx.send(Task71aOutcome::Task71b(Task71bOutcome::AllPropsScaled {
                    result,
                }));
            });
        self.track_71a_worker(spawn, rx, "ScaleBatch");
    }

    pub(crate) fn apply_71b_outcome(&mut self, msg: Task71bOutcome) {
        match msg {
            Task71bOutcome::BrushesBakedToProp { block_ids, result } => match result {
                Ok(baked) => self.commit_propper_bake_71b(block_ids, baked),
                Err(e) => self.finish_71a_err("Propper++", e),
            },
            Task71bOutcome::PropBackupLoaded { entity_id, result } => match result {
                Ok(backup) => self.commit_propper_unbake_71b(entity_id, backup),
                Err(e) => self.finish_71a_err("Propper++", e),
            },
            Task71bOutcome::SinglePropScaled { entity_id, result } => match result {
                Ok(baked) => self.commit_scaled_batch_71b(vec![(vec![entity_id], baked)]),
                Err(e) => self.finish_71a_err("TrueScale", e),
            },
            Task71bOutcome::AllPropsScaled { result } => match result {
                Ok(batches) => self.commit_scaled_batch_71b(batches),
                Err(e) => self.finish_71a_err("TrueScale", e),
            },
        }
    }

    fn commit_propper_bake_71b(&mut self, block_ids: Vec<String>, baked: PropperBakeResult) {
        let model_path = baked.model_path.clone();
        let hulls = baked.hull_count;
        let brushes = baked.brush_count;
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::BakeBrushesToProp(Box::new(BakeBrushesToPropCmd {
                block_ids,
                prop_id: baked.prop_id,
                model_path: baked.model_path,
                anchor_hu: baked.anchor_hu,
                solid: baked.has_phy,
                source_sha256: baked.source_sha256,
            }))])
            .map(|o| o.created_ids)
        };
        match res {
            Ok(created) => {
                let ent_id = created.first().cloned().unwrap_or_default();
                self.ui_state.studio_42b.assets_71a.last_propper_model = Some(model_path.clone());
                self.invalidate_live_asset_caches_71a();
                self.finish_71a_ok(
                    format!("Propper++: {brushes} Brushes -> `{ent_id}` ({hulls} Hüllen)"),
                    format!("Propper++: {brushes} brushes -> `{ent_id}` ({hulls} hull(s))"),
                );
            }
            Err(e) => self.finish_71a_err("Propper++", e),
        }
    }

    fn commit_propper_unbake_71b(&mut self, entity_id: String, backup: PropperSourceBackup) {
        let prop_id = backup.prop_id.clone();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&[Command::UnbakePropToBrushes(Box::new(
                UnbakePropToBrushesCmd { entity_id, backup },
            ))])
            .map(|o| o.created_ids.len())
        };
        match res {
            Ok(n) => self.finish_71a_ok(
                format!("Propper++: `{prop_id}` -> {n} Brushes wiederhergestellt"),
                format!("Propper++: restored {n} brush(es) from `{prop_id}`"),
            ),
            Err(e) => self.finish_71a_err("Propper++", e),
        }
    }

    fn commit_scaled_batch_71b(&mut self, batches: Vec<(Vec<String>, ScalePropBakeResult)>) {
        if batches.is_empty() {
            return self.finish_71a_ok(
                "True-Scale: keine skalierten Props offen".to_owned(),
                "True-Scale: no pending scaled props".to_owned(),
            );
        }
        let variant_count = batches.len();
        let prop_count: usize = batches.iter().map(|(ids, _)| ids.len()).sum();
        let cache_hits = batches.iter().filter(|(_, r)| r.cache_hit).count();
        let last_model = batches.last().map(|(_, r)| r.model_path.clone());
        let cmds: Vec<Command> = batches
            .into_iter()
            .map(|(entity_ids, baked)| {
                Command::ApplyScaledPropBake(Box::new(ApplyScaledPropBakeCmd {
                    entity_ids,
                    source_model: baked.canonical_model_path,
                    baked_model: baked.model_path,
                    scale: baked.scale,
                    cache_key: baked.cache_key,
                    is_foliage: baked.is_foliage,
                    has_phy: baked.has_phy,
                }))
            })
            .collect();
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.apply(&cmds).map(|o| o.modified_ids.len())
        };
        match res {
            Ok(modified) => {
                self.ui_state.studio_42b.assets_71a.last_scaled_model = last_model;
                self.invalidate_live_asset_caches_71a();
                self.finish_71a_ok(
                    format!(
                        "True-Scale: {prop_count} Prop(s), {variant_count} Variante(n) ({cache_hits} Cache, {modified} geändert)"
                    ),
                    format!(
                        "True-Scale: {prop_count} prop(s), {variant_count} variant(s) ({cache_hits} cached, {modified} updated)"
                    ),
                );
            }
            Err(e) => self.finish_71a_err("TrueScale", e),
        }
    }
}

fn snapshot_selected_blocks_71b(sess: &Session) -> (Vec<String>, Vec<Block>) {
    let ids = resolve_selected_block_ids_71a(sess);
    let wanted: BTreeSet<&str> = ids.iter().map(String::as_str).collect();
    let map = sess.map();
    let mut blocks = Vec::new();
    let mut seen = BTreeSet::new();
    for blk in &map.blocks {
        if wanted.contains(blk.id.as_str()) && seen.insert(blk.id.clone()) {
            blocks.push(blk.clone());
        }
    }
    for ent in &map.entities {
        for blk in &ent.blocks {
            if wanted.contains(blk.id.as_str()) && seen.insert(blk.id.clone()) {
                blocks.push(blk.clone());
            }
        }
    }
    (ids, blocks)
}

fn selected_propper_entity_71b(sess: &Session) -> Option<Entity> {
    let map = sess.map();
    for sel in sess.selection() {
        let Some(ent) = map.entities.iter().find(|e| e.id == sel) else {
            continue;
        };
        if ent.classname.trim().eq_ignore_ascii_case("prop_static")
            && prop_ci(ent, PROPPER_ID_KEY).is_some()
        {
            return Some(ent.clone());
        }
    }
    None
}
