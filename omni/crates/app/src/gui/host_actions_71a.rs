//! Paket 7.1a action handlers on [`StudioHost`]. Off-lock background workers live in
//! [`crate::gui::host_actions_71a_workers`].

use std::collections::BTreeSet;
use std::path::PathBuf;

use omni_session::{
    ColorCorrectionPlacement, ColorLutParams, ColorLutPreset, ColorLutSessionSpec, Command,
    FaceSelector, Map, SecretShaderKind, SecretShaderSpec, Session,
    sample_displacement_height_and_normal_at,
};

use crate::gui::assets_71a_sheet::sanitize_slug_preview;
use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditMode;
use crate::gui::studio_71a_state::{Assets71aTab, Assets71aWorkerStatus, UiAction71a};
use crate::gui::workspace_host::StudioHost;

const CAMERA_FOCUS_DIST_HU: f64 = 512.0;

impl StudioHost {
    /// Dispatches `UiAction::Action71a(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_71a(&mut self, action: &UiAction) -> bool {
        let UiAction::Action71a(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction71a::ToggleAssets71aSheet => self.exec_toggle_assets_71a_sheet(),
            UiAction71a::OpenAssets71aTab(tab) => self.exec_open_assets_71a_tab(tab),
            UiAction71a::BrowseMprefabDir => self.exec_browse_mprefab_dir_71a(),
            UiAction71a::ScanMprefabLibrary => self.spawn_scan_mprefab_library_71a(None),
            UiAction71a::SelectMprefab(idx) => {
                if idx < self.ui_state.studio_42b.assets_71a.library_entries.len() {
                    self.ui_state.studio_42b.assets_71a.selected_mprefab = Some(idx);
                    self.bump_overlay();
                }
            }
            UiAction71a::PlaceSelectedMprefab => {
                if let Some(entry) = self.ui_state.studio_42b.assets_71a.selected_entry() {
                    let path = entry.bundle_path.clone();
                    self.spawn_place_mprefab_path_71a(path);
                }
            }
            UiAction71a::HotReloadSelectedMprefab => {
                if let Some(entry) = self.ui_state.studio_42b.assets_71a.selected_entry() {
                    let path = entry.bundle_path.clone();
                    self.spawn_hot_reload_paths_71a(vec![path]);
                }
            }
            UiAction71a::HotReloadAllStale => {
                let paths: Vec<PathBuf> = self
                    .ui_state
                    .studio_42b
                    .assets_71a
                    .stale_hits
                    .iter()
                    .map(|h| h.bundle_path.clone())
                    .collect();
                if !paths.is_empty() {
                    self.spawn_hot_reload_paths_71a(paths);
                }
            }
            UiAction71a::ReplaceSelectedBlockout => {
                if let Some(entry) = self.ui_state.studio_42b.assets_71a.selected_entry() {
                    let path = entry.bundle_path.clone();
                    self.spawn_replace_blockout_path_71a(path);
                }
            }
            UiAction71a::ExportSelectedBlockoutGlb => self.exec_export_blockout_glb_default_71a(),
            UiAction71a::BrowseGlbFile => self.exec_browse_glb_file_71a(),
            UiAction71a::InspectGlb => {
                if let Some(path) = self.ui_state.studio_42b.assets_71a.glb_path.clone() {
                    self.spawn_inspect_glb_path_71a(path);
                }
            }
            UiAction71a::CompileGlbToMprefab => self.exec_compile_glb_default_71a(),
            UiAction71a::PlaceCompiledGlb => {
                if let Some(compiled) = self
                    .ui_state
                    .studio_42b
                    .assets_71a
                    .last_compiled_glb
                    .clone()
                {
                    let path = compiled.staged.bundle_path;
                    self.spawn_place_mprefab_path_71a(path);
                }
            }
            UiAction71a::BrowsePbrMap(slot) => self.exec_browse_pbr_map_71a(slot),
            UiAction71a::BuildPbrBrushMaterial => self.spawn_build_pbr_material_71a(),
            UiAction71a::ApplyPbrMaterialToSelection => self.exec_apply_pbr_to_selection_71a(),
            UiAction71a::BakeSelectedBrushesToProp => self.spawn_bake_brushes_to_prop_71b(),
            UiAction71a::UnbakeSelectedPropToBrushes => self.spawn_unbake_prop_to_brushes_71b(),
            UiAction71a::BakeSelectedPropTrueScale => self.spawn_bake_selected_prop_scale_71b(),
            UiAction71a::ResetSelectedPropScale => self.exec_reset_selected_prop_scale_71b(),
            UiAction71a::BakeAllScaledProps => self.spawn_bake_all_scaled_props_71b(),
            UiAction71a::GenerateSecretLutPreset => self.exec_generate_secret_lut_preset(),
            UiAction71a::GenerateSecretShaderPreset => self.exec_generate_secret_shader_preset(),
        }
        true
    }

    fn exec_toggle_assets_71a_sheet(&mut self) {
        let next = !self.ui_state.studio_42b.assets_71a.open;
        self.ui_state.studio_42b.assets_71a.open = next;
        if next {
            self.close_other_sheets_for_71a();
            if !self.ui_state.studio_42b.assets_71a.initial_scan_done {
                self.spawn_scan_mprefab_library_71a(None);
            }
        }
        self.bump_overlay();
    }

    fn exec_open_assets_71a_tab(&mut self, tab: Assets71aTab) {
        self.ui_state.studio_42b.assets_71a.open = true;
        self.ui_state.studio_42b.assets_71a.tab = tab;
        self.close_other_sheets_for_71a();
        if !self.ui_state.studio_42b.assets_71a.initial_scan_done {
            self.spawn_scan_mprefab_library_71a(None);
        }
        self.bump_overlay();
    }

    fn close_other_sheets_for_71a(&mut self) {
        self.ui_state.terrain_sculpt.landscape.open = false;
        self.ui_state.terrain_sculpt.dressing.open = false;
        self.ui_state.studio_42b.empires_61b.open = false;
        self.ui_state.studio_42b.tactics_62.open = false;
        self.ui_state.studio_42b.release_63a.open = false;
        self.ui_state.studio_42b.world_63b.open = false;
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

    fn exec_export_blockout_glb_default_71a(&mut self) {
        let out_path = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let base = sess
                .project_dir()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(std::env::temp_dir);
            base.join("exports").join("blockout_export.glb")
        };
        self.spawn_export_blockout_glb_71a(out_path);
    }

    fn exec_compile_glb_default_71a(&mut self) {
        let Some(glb_path) = self.ui_state.studio_42b.assets_71a.glb_path.clone() else {
            return;
        };
        let stem = glb_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(sanitize_slug_preview)
            .unwrap_or_else(|| "custom_glb".to_owned());
        let out_mprefab = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.project_dir()
                .map(|d| d.join("mprefabs").join(format!("{stem}.mprefab")))
                .unwrap_or_else(|| {
                    omni_session::custom_asset_fallback_root()
                        .join("mprefabs")
                        .join(format!("{stem}.mprefab"))
                })
        };
        self.spawn_compile_glb_path_71a(glb_path, out_mprefab);
    }

    fn exec_apply_pbr_to_selection_71a(&mut self) {
        let mat = self
            .ui_state
            .studio_42b
            .assets_71a
            .last_built_pbr_material
            .clone()
            .unwrap_or_else(|| {
                format!(
                    "omni_pbr/{}",
                    sanitize_slug_preview(&self.ui_state.studio_42b.assets_71a.pbr_slug)
                )
            });
        let edit_mode = self.ui_state.edit_mode;
        let selected_face = self.ui_state.selected_face;
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let sel = sess.selection();
            let targets: Vec<String> = if sel.len() == 1
                && edit_mode == EditMode::Face
                && let Some((edit_bid, _)) =
                    crate::gui::tools_drag_subobj::selected_editable_block(&sess, &self.ui_state)
            {
                vec![edit_bid]
            } else {
                sel.into_iter()
                    .filter(|id| {
                        sess.map().blocks.iter().any(|b| &b.id == id)
                            || sess
                                .map()
                                .entities
                                .iter()
                                .any(|e| &e.id == id && e.is_brush_entity())
                    })
                    .collect()
            };
            if targets.is_empty() {
                return self.finish_71a_err("PBR", "no block/brush selected");
            }
            let face_sel = if edit_mode == EditMode::Face {
                selected_face.map(FaceSelector::Index)
            } else {
                None
            };
            let cmds: Vec<Command> = targets
                .into_iter()
                .map(|target| Command::Texture {
                    target,
                    face: face_sel.clone(),
                    material: mat.clone(),
                    u_offset: None,
                    v_offset: None,
                    u_scale: None,
                    v_scale: None,
                    rotation: None,
                })
                .collect();
            let count = cmds.len();
            sess.apply(&cmds).map(|_| count)
        };
        match res {
            Ok(n) => {
                self.ui_state.active_material = mat.clone();
                self.ui_state.inspector_draft_material = mat.clone();
                self.finish_71a_ok(
                    format!("Material `{mat}` auf {n} Auswahl angewendet"),
                    format!("Applied `{mat}` to {n} selected item(s)"),
                );
            }
            Err(err) => self.finish_71a_err("PBR", err),
        }
    }

    pub(crate) fn resolve_placement_origin_71a(&self, map: &Map) -> [f64; 3] {
        let cam = self.cameras.get(self.active_view_kind());
        let (forward, _, _) = cam.basis();
        let p = if cam.kind.is_ortho() {
            cam.position
        } else {
            cam.position + forward * CAMERA_FOCUS_DIST_HU
        };
        let z = ground_z_71a(map, p.x, p.y).unwrap_or(0.0);
        [p.x.round(), p.y.round(), z.round()]
    }

    pub(crate) fn invalidate_live_asset_caches_71a(&mut self) {
        self.ui_state.studio_42b.assets_71a.thumb_cache_epoch = self
            .ui_state
            .studio_42b
            .assets_71a
            .thumb_cache_epoch
            .wrapping_add(1);
        self.schedule_asset_cache_reset();
    }

    pub(crate) fn finish_71a_ok(&mut self, msg_de: String, msg_en: String) {
        self.ui_state.studio_42b.assets_71a.status = Assets71aWorkerStatus::Done {
            msg_de: msg_de.clone(),
            msg_en: msg_en.clone(),
        };
        self.log_71a(msg_de, msg_en);
        self.bump_scene();
    }

    pub(crate) fn finish_71a_err(&mut self, tag: &str, err: impl std::fmt::Display) {
        let msg = err.to_string();
        self.ui_state.studio_42b.assets_71a.status = Assets71aWorkerStatus::Error(msg.clone());
        self.ui_state.compile_log.push(format!("{tag}: {msg}"));
        self.open_log_shelf();
    }

    pub(crate) fn log_71a(&mut self, msg_de: String, msg_en: String) {
        let msg = if self.ui_state.lang == Lang::De {
            msg_de
        } else {
            msg_en
        };
        self.ui_state.compile_log.push(msg);
    }

    fn exec_generate_secret_lut_preset(&mut self) {
        let preset = self.ui_state.studio_42b.assets_71a.secret_lut_preset;
        let slug = match preset {
            ColorLutPreset::Neutral => "neutral",
            ColorLutPreset::SolDesert => "sol_desert",
            ColorLutPreset::UmbraIndigo => "umbra_indigo",
            ColorLutPreset::HydroStorm => "hydro_storm",
            ColorLutPreset::GoldVault => "gold_vault",
            ColorLutPreset::OverdriveCrimson => "overdrive_crimson",
            ColorLutPreset::AlpineSteel => "alpine_steel",
        };
        let spec = ColorLutSessionSpec {
            name: slug.to_owned(),
            params: ColorLutParams::from_preset(preset),
            place_entity: Some(ColorCorrectionPlacement {
                targetname: Some(format!("cc_{slug}")),
                ..ColorCorrectionPlacement::default()
            }),
        };
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.generate_color_lut(&spec)
        };
        match res {
            Ok(out) => {
                self.invalidate_live_asset_caches_71a();
                self.finish_71a_ok(
                    format!("LUT erzeugt: {}", out.game_rel_path),
                    format!("Generated LUT: {}", out.game_rel_path),
                );
            }
            Err(err) => self.finish_71a_err("LUT", err),
        }
    }

    fn exec_generate_secret_shader_preset(&mut self) {
        let kind = self.ui_state.studio_42b.assets_71a.secret_shader_kind;
        let (name, primary, secondary) = match kind {
            SecretShaderKind::EnergyConduitScroll => ("conduit", [255, 190, 40], [30, 120, 255]),
            SecretShaderKind::PortalRefractVeil => ("portal_veil", [80, 200, 255], [140, 60, 255]),
            SecretShaderKind::CheapFloodWater => ("flood_water", [40, 125, 165], [190, 230, 245]),
            SecretShaderKind::StatusStripToggle => ("status_strip", [60, 235, 110], [235, 65, 50]),
        };
        let spec = SecretShaderSpec {
            namespace: "secret_preset".to_owned(),
            name: name.to_owned(),
            kind,
            primary_rgb: primary,
            secondary_rgb: secondary,
            scroll_rate: 0.35,
            scroll_angle: 0.0,
            frame_count: 8,
        };
        let res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.generate_secret_shader(&spec)
        };
        match res {
            Ok(out) => {
                self.ui_state.studio_42b.assets_71a.last_built_pbr_material =
                    Some(out.material_name.clone());
                self.invalidate_live_asset_caches_71a();
                self.finish_71a_ok(
                    format!("Shader erzeugt: {}", out.material_name),
                    format!("Generated shader: {}", out.material_name),
                );
            }
            Err(err) => self.finish_71a_err("Shader", err),
        }
    }
}

pub(crate) fn resolve_selected_block_ids_71a(sess: &Session) -> Vec<String> {
    let mut ids = Vec::new();
    let mut seen = BTreeSet::new();
    let map = sess.map();
    for sel in sess.selection() {
        if map.blocks.iter().any(|b| b.id == sel) && seen.insert(sel.clone()) {
            ids.push(sel);
        } else if let Some(ent) = map
            .entities
            .iter()
            .find(|e| e.id == sel && e.is_brush_entity())
        {
            for blk in &ent.blocks {
                if seen.insert(blk.id.clone()) {
                    ids.push(blk.id.clone());
                }
            }
        }
    }
    ids
}

fn ground_z_71a(map: &Map, x: f64, y: f64) -> Option<f64> {
    if let Some((z, _)) = sample_displacement_height_and_normal_at(&map.blocks, x, y, None) {
        return Some(z);
    }
    map.blocks
        .iter()
        .filter(|b| {
            !b.faces
                .iter()
                .all(|f| f.material.to_ascii_lowercase().contains("toolsskybox"))
        })
        .filter_map(|b| b.bounds().ok())
        .filter(|a| x >= a.min.x && x <= a.max.x && y >= a.min.y && y <= a.max.y)
        .map(|a| a.max.z)
        .reduce(f64::max)
}
