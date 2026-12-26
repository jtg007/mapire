//! Paket 5.2 action handlers on [`StudioHost`]: inline landscape generator sheet, custom
//! heightmap picker, GPU `_v1` synthesized `WorldVertexTransition` upload, and structure stitching.

use std::collections::BTreeSet;
use std::path::PathBuf;

use omni_session::{
    Command, Session, block_has_displacement, flat_floor_area, is_cave_seal_block,
    is_foundation_block,
};
use omni_view::canonical_material_key;

use crate::gui::chrome::UiAction;
use crate::gui::host_models::synth_to_blend_upload;
use crate::gui::i18n::Lang;
use crate::gui::look_adapter::compute_map_bounds;
use crate::gui::studio_51a_state::DEFAULT_BLEND_MATERIAL;
use crate::gui::studio_52_state::UiAction52;
use crate::gui::workspace_host::StudioHost;

const SYNTH_PREFIX: &str = "omni_synth/";

impl StudioHost {
    /// Dispatches `UiAction::Action52(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_52(&mut self, action: &UiAction) -> bool {
        let UiAction::Action52(sub) = action else {
            return false;
        };
        match *sub {
            UiAction52::ToggleLandscapeSheet => self.exec_toggle_landscape_sheet(),
            UiAction52::InsertLandscape => self.exec_insert_landscape(),
            UiAction52::PickCustomHeightmap => self.exec_pick_custom_heightmap(),
            UiAction52::ClearCustomHeightmap => self.exec_clear_custom_heightmap(),
            UiAction52::StitchTerrainToStructures => self.exec_stitch_terrain_to_structures(),
        }
        true
    }

    fn exec_toggle_landscape_sheet(&mut self) {
        let next = !self.ui_state.terrain_sculpt.landscape.open;
        self.ui_state.terrain_sculpt.landscape.open = next;
        if next {
            self.ui_state.terrain_sculpt.dressing.open = false;
            self.ui_state.studio_42b.empires_61b.open = false;
            self.ui_state.studio_42b.tactics_62.open = false;
            self.ui_state.studio_42b.release_63a.open = false;
            self.ui_state.studio_42b.world_63b.open = false;
            self.ui_state.studio_42b.assets_71a.open = false;
            self.ui_state.studio_42b.rescue_73.open = false;
            self.ui_state.studio_42b.opt.close_overlay();
            self.ui_state.show_tie_entity_popover = false;
            self.ui_state.show_brush_ops_popover = false;
            self.ui_state.show_arch_shapes_popover = false;
            self.ui_state.face_edit.open = false;
            self.ui_state.inspector_42a.map_properties_open = false;
            self.ui_state.inspector_42a.entity_report_open = false;
            self.ui_state.studio_42b.io_editor_open = false;
            self.ui_state.studio_43a.paste_special_open = false;
            self.ui_state.studio_43a.instance_prompt = None;
            self.ui_state.show_search = false;
            self.ui_state.search_focus_pending = false;
            self.ui_state.show_project_popover = false;
        }
    }

    fn exec_pick_custom_heightmap(&mut self) {
        let preferred = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            self.dialogs
                .last_dir()
                .map(PathBuf::from)
                .or_else(|| {
                    sess.project_dir()
                        .and_then(|p| p.parent())
                        .map(PathBuf::from)
                })
                .or_else(|| {
                    sess.source_vmf()
                        .and_then(|p| p.parent())
                        .map(PathBuf::from)
                })
        };
        self.dialogs
            .spawn_open_heightmap_dialog(preferred.as_deref(), self.ui_state.lang);
    }

    fn exec_clear_custom_heightmap(&mut self) {
        let ls = &mut self.ui_state.terrain_sculpt.landscape;
        let had_hm = ls.custom_heightmap.take().is_some();
        let had_name = ls.custom_heightmap_name.take().is_some();
        if had_hm || had_name {
            let msg = if self.ui_state.lang == Lang::De {
                "Eigene Heightmap entfernt (prozeduraler Archetyp aktiv)"
            } else {
                "Cleared custom heightmap (procedural archetype active)"
            };
            self.ui_state.compile_log.push(msg.to_owned());
        }
    }

    fn exec_insert_landscape(&mut self) {
        // The brush starts with a plain grass; only a material that the user picked replaces the
        // painted ground of the chosen landscape.
        let picked = self.ui_state.terrain_sculpt.active_blend_material.trim();
        let own_material = if picked.eq_ignore_ascii_case(DEFAULT_BLEND_MATERIAL) {
            String::new()
        } else {
            picked.to_owned()
        };
        let de = self.ui_state.lang == Lang::De;
        let arc = self.backend().session();
        let (result, new_bounds) = {
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let landscape = &self.ui_state.terrain_sculpt.landscape;
            let cfg = landscape.to_landscape_config(&own_material, flat_floor_area(sess.map()));
            let was_empty = sess.map().blocks.is_empty() && sess.map().entities.is_empty();
            let res = sess.insert_landscape(&cfg);
            let bounds = (res.is_ok() && was_empty).then(|| compute_map_bounds(sess.map()));
            (res, bounds)
        };
        match result {
            Ok(summary) => {
                self.ui_state.terrain_sculpt.landscape.last_pockets = summary.pockets;
                if let Some(synth) = summary.synthesized {
                    let mat_key = canonical_material_key(&synth.material_name);
                    self.ui_state.terrain_sculpt.active_blend_material =
                        synth.material_name.clone();
                    self.uploaded_materials.insert(mat_key);
                    self.pending_blend_uploads
                        .push(synth_to_blend_upload(&synth));
                }
                if let Some(bounds) = new_bounds {
                    self.cameras.frame_all(&bounds);
                    self.bump_camera();
                }
                self.ui_state.terrain_sculpt.landscape.open = false;
                let msg = if de {
                    format!(
                        "Landschaft eingefügt: {} Blöcke, {} Props, {} Fundamente, {} Überhang-Verts",
                        summary.blocks_added,
                        summary.props_added,
                        summary.foundations_added,
                        summary.overhang_vertices
                    )
                } else {
                    format!(
                        "Inserted landscape: {} blocks, {} props, {} foundations, {} overhang verts",
                        summary.blocks_added,
                        summary.props_added,
                        summary.foundations_added,
                        summary.overhang_vertices
                    )
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => {
                let prefix = if de { "Landschaft" } else { "Landscape" };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
                self.open_log_shelf();
            }
        }
    }

    fn exec_stitch_terrain_to_structures(&mut self) {
        let collar_width_hu = self
            .ui_state
            .terrain_sculpt
            .landscape
            .collar_width_hu
            .clamp(32.0, 256.0);
        let de = self.ui_state.lang == Lang::De;
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let structure_ids = selected_structure_ids(&sess);
        let cmd = Command::StitchTerrainToStructures {
            structure_ids,
            collar_width_hu,
            add_foundations: true,
            blend_collar_alpha: true,
            foundation_material: None,
        };
        match sess.apply(&[cmd]) {
            Ok(outcome) => {
                let created: BTreeSet<&str> =
                    outcome.created_ids.iter().map(String::as_str).collect();
                let found_count = sess
                    .map()
                    .blocks
                    .iter()
                    .filter(|b| created.contains(b.id.as_str()) && is_foundation_block(b))
                    .count();
                let msg = if de {
                    format!(
                        "Gelände an Gebäude angepasst (Kragen {collar_width_hu:.0} HU, {found_count} Fundamente)"
                    )
                } else {
                    format!(
                        "Stitched terrain to structures (collar {collar_width_hu:.0} HU, {found_count} foundations)"
                    )
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => {
                let prefix = if de { "Anpassen" } else { "Stitch" };
                self.ui_state.compile_log.push(format!("{prefix}: {err}"));
                self.open_log_shelf();
            }
        }
    }

    /// Non-blockingly queues `omni_synth/` materials referenced by worldspawn or entity blocks onto
    /// the background `"omni-asset-streamer"` worker (zero main-thread disk I/O).
    pub(crate) fn queue_project_synth_materials(&mut self) {
        let (proj_dir, synth_mats) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let mut mats = BTreeSet::new();
            for block in sess
                .map()
                .blocks
                .iter()
                .chain(sess.map().entities.iter().flat_map(|e| e.blocks.iter()))
            {
                for face in &block.faces {
                    let norm = face
                        .material
                        .trim()
                        .replace('\\', "/")
                        .trim_start_matches('/')
                        .to_ascii_lowercase();
                    if norm.starts_with(SYNTH_PREFIX) {
                        mats.insert(norm);
                    }
                }
            }
            let dir = sess.project_dir().map(PathBuf::from);
            (dir, mats)
        };
        for mat in synth_mats {
            let key = canonical_material_key(&mat);
            if self.uploaded_materials.contains(&key) {
                continue;
            }
            let _ = self
                .asset_streamer
                .request_project_blend_material(proj_dir.clone(), &mat);
        }
        self.ui_state.studio_43b.streaming_pending = self.asset_streamer.pending_count();
    }

    /// Returns material names currently queued for GPU `WorldVertexTransition` upload.
    pub fn pending_blend_upload_names(&self) -> Vec<String> {
        self.pending_blend_uploads
            .iter()
            .map(|u| u.material.clone())
            .collect()
    }
    /// Returns `true` when `material` is marked uploaded / queued on this host.
    pub fn has_uploaded_material(&self, material: &str) -> bool {
        self.uploaded_materials
            .contains(&canonical_material_key(material))
    }
}

fn selected_structure_ids(sess: &Session) -> Vec<String> {
    let mut ids = Vec::new();
    for sel in sess.selection() {
        if let Some(blk) = sess.map().blocks.iter().find(|b| b.id == sel) {
            if !block_has_displacement(blk) && !is_foundation_block(blk) && !is_cave_seal_block(blk)
            {
                ids.push(sel);
            }
        } else if let Some(ent) = sess.map().entities.iter().find(|e| e.id == sel)
            && ent.is_brush_entity()
        {
            ids.push(sel);
        }
    }
    ids
}
