//! Off-lock Paket 7.1a background workers: native `rfd` pickers, `.mprefab` library scanning,
//! staging for Place / Blockout-Replace / Hot-Reload, blockout `.glb` export, `.glb` inspect &
//! StudioMDL compile, and PBR / `$ssbump` brush material building.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use omni_session::{
    BlockoutSealerMode, CompiledAndStagedGlb, GlbCompileRequest, GlbInspectionReport,
    MprefabLibraryEntry, PbrBrushImportRequest, PbrBrushImportResult, StagedMprefabInfo,
    StaleMprefabHit, compile_glb_to_mprefab_offlock, default_mprefab_library_dirs,
    detect_stale_placed_mprefabs, discover_empires_game_dir, discover_studiomdl_summary,
    export_blockout_glb_from_map, import_pbr_brush_material_offlock, inspect_glb_offlock,
    scan_mprefab_library_entries, stage_mprefab_bundle_offlock,
};

use crate::gui::host_actions_71a::resolve_selected_block_ids_71a;
use crate::gui::host_actions_71a_apply::read_brush_image;
use crate::gui::i18n::Lang;
use crate::gui::studio_71a_state::{Assets71aWorkerStatus, PbrMapSlot};
use crate::gui::workspace_host::StudioHost;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Picker71aKind {
    MprefabDir,
    GlbFile,
    PbrMap(PbrMapSlot),
}

/// Non-blocking receiver for an off-thread `rfd::FileDialog` picker.
pub(crate) struct Active71aFilePicker {
    pub(crate) rx: mpsc::Receiver<(Picker71aKind, Option<PathBuf>)>,
}

/// Completed payload from an off-lock Paket 7.1a background worker.
pub(crate) enum Task71aOutcome {
    LibraryScanned {
        entries: Vec<MprefabLibraryEntry>,
        stale: Vec<StaleMprefabHit>,
        studiomdl_label: Option<String>,
        auto_select: Option<PathBuf>,
    },
    MprefabStagedForPlace {
        result: Result<StagedMprefabInfo, String>,
    },
    MprefabStagedForReplace {
        block_ids: Vec<String>,
        mode: BlockoutSealerMode,
        inset_hu: f64,
        yaw_deg: f64,
        scale: f64,
        result: Result<StagedMprefabInfo, String>,
    },
    MprefabStagedForHotReload {
        result: Result<Vec<StagedMprefabInfo>, String>,
    },
    BlockoutExportedGlb {
        result: Result<(PathBuf, usize, usize, Vec<String>), String>,
    },
    GlbInspected {
        result: Result<GlbInspectionReport, String>,
    },
    GlbCompiled {
        result: Result<CompiledAndStagedGlb, String>,
    },
    PbrBuilt {
        result: Result<PbrBrushImportResult, String>,
    },
    Task71b(crate::gui::host_actions_71b::Task71bOutcome),
}

/// Non-blocking receiver for an in-flight Paket 7.1a background worker.
pub(crate) struct Active71aTaskWorker {
    pub(crate) rx: mpsc::Receiver<Task71aOutcome>,
}

impl StudioHost {
    pub(crate) fn has_71a_background_work(&self) -> bool {
        self.picker_71a.is_some() || self.worker_71a.is_some()
    }

    pub(crate) fn abort_71a_workers_for_document_switch(&mut self) {
        self.picker_71a = None;
        self.worker_71a = None;
    }

    pub(crate) fn poll_71a_workers(&mut self) -> bool {
        let mut changed = false;
        if let Some(picker) = self.picker_71a.as_ref() {
            match picker.rx.try_recv() {
                Ok((kind, maybe_path)) => {
                    self.picker_71a = None;
                    changed = true;
                    if let Some(path) = maybe_path {
                        self.apply_picker_71a_path(kind, path);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.picker_71a = None;
                    changed = true;
                }
            }
        }
        let outcome = match self.worker_71a.as_ref() {
            Some(w) => match w.rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.worker_71a = None;
                    self.finish_71a_err("Assets71a", "7.1a worker terminated unexpectedly");
                    return true;
                }
            },
            None => None,
        };
        if let Some(msg) = outcome {
            self.worker_71a = None;
            self.apply_71a_outcome(msg);
            changed = true;
        }
        changed
    }

    pub(crate) fn exec_browse_mprefab_dir_71a(&mut self) {
        let title = if self.ui_state.lang == Lang::De {
            ".mprefab-Bibliotheksordner waehlen"
        } else {
            "Choose .mprefab Library Folder"
        };
        self.spawn_picker_71a(Picker71aKind::MprefabDir, title, true, &[]);
    }

    pub(crate) fn exec_browse_glb_file_71a(&mut self) {
        let title = if self.ui_state.lang == Lang::De {
            ".glb Modell waehlen"
        } else {
            "Choose .glb Model"
        };
        self.spawn_picker_71a(Picker71aKind::GlbFile, title, false, &["glb", "GLB"]);
    }

    pub(crate) fn exec_browse_pbr_map_71a(&mut self, slot: PbrMapSlot) {
        let title = if self.ui_state.lang == Lang::De {
            format!("PBR-Textur waehlen ({slot:?})")
        } else {
            format!("Choose PBR Texture ({slot:?})")
        };
        let exts = ["png", "PNG", "tga", "TGA", "ppm", "PPM"];
        self.spawn_picker_71a(Picker71aKind::PbrMap(slot), &title, false, &exts);
    }

    /// Scans `.mprefab` library dirs and detects stale placed instances + StudioMDL off-lock.
    pub fn spawn_scan_mprefab_library_71a(&mut self, extra_dir: Option<PathBuf>) {
        if self.worker_71a.is_some() {
            return;
        }
        if let Some(ref d) = extra_dir {
            self.ui_state.studio_42b.assets_71a.custom_library_dir = Some(d.clone());
        }
        let custom_dir = self
            .ui_state
            .studio_42b
            .assets_71a
            .custom_library_dir
            .clone();
        let (proj_dir, map_snap) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                sess.project_dir().map(Path::to_path_buf),
                sess.map().clone(),
            )
        };
        let game_dir = discover_empires_game_dir();
        self.set_71a_running(
            "Scanne .mprefab-Bibliothek".to_owned(),
            "Scanning .mprefab library".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-scan".to_owned())
            .spawn(move || {
                let mut dirs = Vec::new();
                if let Some(c) = custom_dir {
                    dirs.push(c);
                }
                for d in default_mprefab_library_dirs(proj_dir.as_deref()) {
                    if !dirs.contains(&d) {
                        dirs.push(d);
                    }
                }
                let entries = scan_mprefab_library_entries(&dirs);
                let stale = detect_stale_placed_mprefabs(&map_snap, &entries);
                let studiomdl_label =
                    discover_studiomdl_summary(game_dir.as_deref()).map(|(lbl, _)| lbl);
                let _ = tx.send(Task71aOutcome::LibraryScanned {
                    entries,
                    stale,
                    studiomdl_label,
                    auto_select: extra_dir,
                });
            });
        self.track_71a_worker(spawn, rx, "MprefabScan");
    }

    /// Stages an `.mprefab` off-lock and places it atomically via `Command::PlaceMprefab`.
    pub fn spawn_place_mprefab_path_71a(&mut self, bundle_path: PathBuf) {
        if self.worker_71a.is_some() {
            return;
        }
        let staging_root = self.session_staging_root_71a();
        self.set_71a_running("Stage .mprefab".to_owned(), "Staging .mprefab".to_owned());
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-place".to_owned())
            .spawn(move || {
                let result = stage_mprefab_bundle_offlock(&bundle_path, &staging_root);
                let _ = tx.send(Task71aOutcome::MprefabStagedForPlace { result });
            });
        self.track_71a_worker(spawn, rx, "PlaceMprefab");
    }

    /// Stages an `.mprefab` off-lock and replaces the selected blockout via `ReplaceBlockoutWithMprefab`.
    pub fn spawn_replace_blockout_path_71a(&mut self, bundle_path: PathBuf) {
        if self.worker_71a.is_some() {
            return;
        }
        let (block_ids, staging_root) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                resolve_selected_block_ids_71a(&sess),
                sess.asset_staging_root(),
            )
        };
        if block_ids.is_empty() {
            return self.finish_71a_err("ReplaceBlockout", "no blockout brushes selected");
        }
        let st = &self.ui_state.studio_42b.assets_71a;
        let (mode, inset_hu, yaw_deg, scale) = (
            st.sealer_mode,
            st.sealer_inset_hu.clamp(0.0, 256.0),
            st.place_yaw_deg,
            st.place_scale.clamp(0.1, 10.0),
        );
        self.set_71a_running(
            "Ersetze Blockout durch .mprefab".to_owned(),
            "Replacing blockout with .mprefab".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-replace".to_owned())
            .spawn(move || {
                let result = stage_mprefab_bundle_offlock(&bundle_path, &staging_root);
                let _ = tx.send(Task71aOutcome::MprefabStagedForReplace {
                    block_ids,
                    mode,
                    inset_hu,
                    yaw_deg,
                    scale,
                    result,
                });
            });
        self.track_71a_worker(spawn, rx, "ReplaceBlockout");
    }

    /// Stages one or more `.mprefab` bundles off-lock and atomically hot-reloads placed instances.
    pub fn spawn_hot_reload_paths_71a(&mut self, bundle_paths: Vec<PathBuf>) {
        if self.worker_71a.is_some() || bundle_paths.is_empty() {
            return;
        }
        let staging_root = self.session_staging_root_71a();
        self.set_71a_running(
            "Hot-Reload .mprefab".to_owned(),
            "Hot-reloading .mprefab".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-reload".to_owned())
            .spawn(move || {
                let mut staged = Vec::with_capacity(bundle_paths.len());
                let mut err = None;
                for p in &bundle_paths {
                    match stage_mprefab_bundle_offlock(p, &staging_root) {
                        Ok(info) => staged.push(info),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                let result = match err {
                    Some(e) => Err(e),
                    None => Ok(staged),
                };
                let _ = tx.send(Task71aOutcome::MprefabStagedForHotReload { result });
            });
        self.track_71a_worker(spawn, rx, "HotReload");
    }

    /// Exports selected blockout brushes to a `.glb` with `UCX_*` collision hulls off-lock.
    pub fn spawn_export_blockout_glb_71a(&mut self, out_path: PathBuf) {
        if self.worker_71a.is_some() {
            return;
        }
        let (map_snap, block_ids) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (sess.map().clone(), resolve_selected_block_ids_71a(&sess))
        };
        if block_ids.is_empty() {
            return self.finish_71a_err("ExportGlb", "no blockout brushes selected");
        }
        let scale = self.ui_state.studio_42b.assets_71a.glb_scale.to_preset();
        self.set_71a_running(
            "Exportiere Blockout -> .glb".to_owned(),
            "Exporting blockout -> .glb".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-export-glb".to_owned())
            .spawn(move || {
                let result =
                    export_blockout_glb_from_map(&map_snap, &block_ids, &out_path, scale, true)
                        .map(|r| {
                            (
                                r.output_path,
                                r.source_block_ids.len(),
                                r.collision_hull_count,
                                r.warnings,
                            )
                        });
                let _ = tx.send(Task71aOutcome::BlockoutExportedGlb { result });
            });
        self.track_71a_worker(spawn, rx, "ExportGlb");
    }

    /// Headlessly inspects a `.glb` and validates 3-way VPhysics collision off-lock.
    pub fn spawn_inspect_glb_path_71a(&mut self, glb_path: PathBuf) {
        if self.worker_71a.is_some() {
            return;
        }
        self.ui_state.studio_42b.assets_71a.glb_path = Some(glb_path.clone());
        let st = &self.ui_state.studio_42b.assets_71a;
        let (scale, mode) = (st.glb_scale.to_preset(), st.glb_collision_mode);
        let id_ov = (!st.glb_asset_id_override.trim().is_empty())
            .then(|| st.glb_asset_id_override.trim().to_owned());
        self.set_71a_running(
            "Pruefe .glb VPhysics".to_owned(),
            "Inspecting .glb VPhysics".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-inspect-glb".to_owned())
            .spawn(move || {
                let result = inspect_glb_offlock(&glb_path, scale, mode, id_ov.as_deref());
                let _ = tx.send(Task71aOutcome::GlbInspected { result });
            });
        self.track_71a_worker(spawn, rx, "InspectGlb");
    }

    /// Compiles a `.glb` to `.mprefab` via `studiomdl++` and stages it live off-lock.
    pub fn spawn_compile_glb_path_71a(&mut self, glb_path: PathBuf, out_mprefab: PathBuf) {
        if self.worker_71a.is_some() {
            return;
        }
        self.ui_state.studio_42b.assets_71a.glb_path = Some(glb_path.clone());
        let staging_root = self.session_staging_root_71a();
        let st = &self.ui_state.studio_42b.assets_71a;
        let mut req = GlbCompileRequest::new(glb_path, out_mprefab);
        req.scale_preset = st.glb_scale.to_preset();
        req.collision_mode = st.glb_collision_mode;
        req.surfaceprop = st.glb_surfaceprop.clone();
        req.max_texture_px = st.glb_max_texture_px;
        if !st.glb_asset_id_override.trim().is_empty() {
            req.asset_id = Some(st.glb_asset_id_override.trim().to_owned());
        }
        req.game_dir = discover_empires_game_dir();
        self.set_71a_running(
            "Kompiliere .glb -> .mprefab".to_owned(),
            "Compiling .glb -> .mprefab".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-compile-glb".to_owned())
            .spawn(move || {
                let result = compile_glb_to_mprefab_offlock(&req, &staging_root);
                let _ = tx.send(Task71aOutcome::GlbCompiled { result });
            });
        self.track_71a_worker(spawn, rx, "CompileGlb");
    }

    /// Reads PBR images and builds a `LightmappedGeneric` `$ssbump`/DX9 brush material off-lock.
    pub fn spawn_build_pbr_material_71a(&mut self) {
        if self.worker_71a.is_some() {
            return;
        }
        let st = &self.ui_state.studio_42b.assets_71a;
        let Some(albedo_path) = st.pbr_albedo_path.clone() else {
            return self.finish_71a_err("PBR", "albedo image required");
        };
        let (height_p, normal_p, rough_p, ao_p) = (
            st.pbr_height_path.clone(),
            st.pbr_normal_path.clone(),
            st.pbr_roughness_path.clone(),
            st.pbr_ao_path.clone(),
        );
        let (slug, bump_mode, bump_scale, invert_y, max_dim, surfaceprop) = (
            st.pbr_slug.clone(),
            st.pbr_bump_mode,
            st.pbr_bump_scale,
            st.pbr_invert_normal_green,
            st.pbr_max_res,
            st.pbr_surfaceprop.clone(),
        );
        let asset_root = self.session_staging_root_71a();
        self.set_71a_running(
            format!("Baue PBR-Material `{slug}`"),
            format!("Building PBR material `{slug}`"),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-pbr".to_owned())
            .spawn(move || {
                let result = (|| {
                    let albedo = read_brush_image(&albedo_path)?;
                    let mut req = PbrBrushImportRequest::new(slug, albedo);
                    req.height = height_p.as_deref().map(read_brush_image).transpose()?;
                    req.normal = normal_p.as_deref().map(read_brush_image).transpose()?;
                    req.roughness = rough_p.as_deref().map(read_brush_image).transpose()?;
                    req.ao = ao_p.as_deref().map(read_brush_image).transpose()?;
                    req.bump_mode = bump_mode;
                    req.bump_scale = bump_scale;
                    req.invert_normal_green = invert_y;
                    req.max_dim = max_dim;
                    req.surfaceprop = surfaceprop;
                    import_pbr_brush_material_offlock(&req, &asset_root)
                })();
                let _ = tx.send(Task71aOutcome::PbrBuilt { result });
            });
        self.track_71a_worker(spawn, rx, "PBR");
    }

    fn apply_picker_71a_path(&mut self, kind: Picker71aKind, path: PathBuf) {
        match kind {
            Picker71aKind::MprefabDir => self.spawn_scan_mprefab_library_71a(Some(path)),
            Picker71aKind::GlbFile => {
                self.ui_state.studio_42b.assets_71a.glb_path = Some(path);
                self.ui_state.studio_42b.assets_71a.glb_inspection = None;
            }
            Picker71aKind::PbrMap(slot) => {
                self.ui_state
                    .studio_42b
                    .assets_71a
                    .set_pbr_map_path(slot, path);
            }
        }
    }

    fn spawn_picker_71a(&mut self, kind: Picker71aKind, title: &str, is_dir: bool, exts: &[&str]) {
        if self.picker_71a.is_some() || self.worker_71a.is_some() {
            return;
        }
        let title = title.to_owned();
        let exts: Vec<String> = exts.iter().map(|s| (*s).to_owned()).collect();
        let start_dir = self
            .dialogs
            .last_dir()
            .filter(|p| p.is_dir())
            .map(Path::to_path_buf);
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-71a-picker".to_owned())
            .spawn(move || {
                let mut dlg = rfd::FileDialog::new().set_title(&title);
                if let Some(d) = start_dir.as_deref() {
                    dlg = dlg.set_directory(d);
                }
                let picked = if is_dir {
                    dlg.pick_folder()
                } else {
                    if !exts.is_empty() {
                        let refs: Vec<&str> = exts.iter().map(String::as_str).collect();
                        dlg = dlg.add_filter("Files", &refs);
                    }
                    dlg.pick_file()
                };
                let _ = tx.send((kind, picked));
            });
        match spawn {
            Ok(_) => self.picker_71a = Some(Active71aFilePicker { rx }),
            Err(e) => self.finish_71a_err("Picker71a", format!("picker spawn failed: {e}")),
        }
    }

    pub(crate) fn session_staging_root_71a(&self) -> PathBuf {
        let arc = self.backend().session();
        let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        sess.asset_staging_root()
    }

    pub(crate) fn set_71a_running(&mut self, label_de: String, label_en: String) {
        self.ui_state.studio_42b.assets_71a.status =
            Assets71aWorkerStatus::Running { label_de, label_en };
    }

    pub(crate) fn track_71a_worker(
        &mut self,
        spawn: std::io::Result<thread::JoinHandle<()>>,
        rx: mpsc::Receiver<Task71aOutcome>,
        tag: &str,
    ) {
        match spawn {
            Ok(_) => self.worker_71a = Some(Active71aTaskWorker { rx }),
            Err(e) => self.finish_71a_err(tag, format!("worker spawn failed: {e}")),
        }
    }
}
