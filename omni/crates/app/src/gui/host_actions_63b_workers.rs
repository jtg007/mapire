//! Off-lock Paket 6.3b background workers: native `rfd` panorama picker, panorama -> 6-face
//! VTF/VMT converter, `detail_omni.vbsp` / `omni_foliage.rad` stager, and cubemap bake runner.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use omni_session::{
    Command, CubemapBakeMode, CubemapBakePlan, CubemapBakeReport, PanoramaConvertOptions,
    PanoramaConvertResult, Staged63bAssetsReport, apply_panorama_atmosphere_to_session,
    convert_panorama_to_skybox, custom_skybox_fallback_root, discover_empires_game_dir,
    global_asset_catalog, load_panorama_file, plan_cubemap_bake, run_cubemap_bake,
    sanitize_map_name, write_foliage_rad, write_paket_63b_world_assets,
};

use crate::gui::host_actions_63b::find_compiled_bsp_63b;
use crate::gui::i18n::Lang;
use crate::gui::studio_63b_state::World63bWorkerStatus;
use crate::gui::workspace_host::StudioHost;

const DEFAULT_FOG_COLOR: &str = "185 204 226";
const CUBEMAP_TIMEOUT_SECS: u64 = 120;

/// Non-blocking receiver for an off-thread `rfd::FileDialog` panorama picker.
pub(crate) struct Active63bFilePicker {
    pub(crate) rx: mpsc::Receiver<Option<PathBuf>>,
}

/// Completed payload from an off-lock Paket 6.3b background task.
pub(crate) enum Task63bOutcome {
    PanoramaImported {
        path: PathBuf,
        root: PathBuf,
        auto_sync_atmo: bool,
        result: Result<PanoramaConvertResult, String>,
    },
    AssetsStaged {
        out_dir: PathBuf,
        result: Result<(Staged63bAssetsReport, PathBuf, usize), String>,
    },
    CubemapPlanned {
        plan: CubemapBakePlan,
    },
    CubemapBaked {
        result: Result<CubemapBakeReport, String>,
    },
}

/// Non-blocking receiver for an in-flight Paket 6.3b background worker.
pub(crate) struct Active63bTaskWorker {
    pub(crate) rx: mpsc::Receiver<Task63bOutcome>,
}

impl StudioHost {
    pub(crate) fn has_63b_background_work(&self) -> bool {
        self.picker_63b.is_some() || self.worker_63b.is_some()
    }

    /// Detaches any pending 6.3b picker/task worker on New/Open so stale results never land on a
    /// newly opened document.
    pub(crate) fn abort_63b_workers_for_document_switch(&mut self) {
        self.picker_63b = None;
        self.worker_63b = None;
    }

    /// Polls any in-flight 6.3b file picker or background task worker without blocking the UI.
    pub(crate) fn poll_63b_workers(&mut self) -> bool {
        let mut changed = false;
        if let Some(picker) = self.picker_63b.as_ref() {
            match picker.rx.try_recv() {
                Ok(maybe_path) => {
                    self.picker_63b = None;
                    changed = true;
                    if let Some(path) = maybe_path {
                        self.exec_import_panorama_path(path);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.picker_63b = None;
                    changed = true;
                }
            }
        }
        let outcome = match self.worker_63b.as_ref() {
            Some(w) => match w.rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.worker_63b = None;
                    self.finish_63b_err("World63b", "6.3b worker terminated unexpectedly");
                    return true;
                }
            },
            None => None,
        };
        if let Some(msg) = outcome {
            self.worker_63b = None;
            self.apply_63b_task_outcome(msg);
            changed = true;
        }
        changed
    }

    pub(crate) fn exec_pick_panorama_file(&mut self) {
        if self.picker_63b.is_some() || self.worker_63b.is_some() {
            return;
        }
        let lang = self.ui_state.lang;
        let preferred = self
            .dialogs
            .last_dir()
            .filter(|p| p.is_dir())
            .map(Path::to_path_buf);
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-63b-pano-picker".to_owned())
            .spawn(move || {
                let mut dlg = rfd::FileDialog::new();
                if let Some(dir) = preferred.as_deref() {
                    dlg = dlg.set_directory(dir);
                }
                let (title, flt) = if lang == Lang::De {
                    (
                        "360-Grad Panorama wählen (.hdr/.png/.tga/.ppm)",
                        "Panorama (hdr, png, tga, ppm)",
                    )
                } else {
                    (
                        "Choose 360 Panorama (.hdr/.png/.tga/.ppm)",
                        "Panorama (hdr, png, tga, ppm)",
                    )
                };
                let exts = ["hdr", "HDR", "png", "PNG", "tga", "TGA", "ppm", "PPM"];
                let _ = tx.send(dlg.set_title(title).add_filter(flt, &exts).pick_file());
            });
        match spawn {
            Ok(_) => self.picker_63b = Some(Active63bFilePicker { rx }),
            Err(err) => self.finish_63b_err("Panorama", format!("picker spawn failed: {err}")),
        }
    }

    pub(crate) fn exec_import_panorama_path(&mut self, path: PathBuf) {
        if self.worker_63b.is_some() {
            return;
        }
        let st = &self.ui_state.studio_42b.world_63b;
        let skyname = match st.skyname.trim() {
            "" => "omni_custom_sky".to_owned(),
            s => s.to_owned(),
        };
        let opts = PanoramaConvertOptions {
            skyname: skyname.clone(),
            face_size: st.face_size,
            format: st.pano_format,
            exposure_ev: st.exposure_ev,
            rotation_deg: st.rotation_deg,
            write_ldr_fallback: true,
        };
        let auto_sync_atmo = st.auto_sync_atmo;
        let root = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.project_dir()
                .map(Path::to_path_buf)
                .unwrap_or_else(custom_skybox_fallback_root)
        };
        self.set_63b_running(
            format!("Importiere Panorama `{skyname}`"),
            format!("Importing panorama `{skyname}`"),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-63b-panorama".to_owned())
            .spawn(move || {
                let result = load_panorama_file(&path).and_then(|pano| {
                    convert_panorama_to_skybox(&pano, &root, &opts).map_err(|e| e.to_string())
                });
                let _ = tx.send(Task63bOutcome::PanoramaImported {
                    path,
                    root,
                    auto_sync_atmo,
                    result,
                });
            });
        self.track_63b_worker(spawn, rx, "Panorama");
    }

    pub(crate) fn exec_stage_detail_and_rad_assets(&mut self) {
        if self.worker_63b.is_some() {
            return;
        }
        let (map_snap, fog_color, out_dir) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let fog = sess
                .map()
                .entities
                .iter()
                .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
                .and_then(|e| {
                    e.properties
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("fogcolor"))
                        .map(|(_, v)| v.trim().to_owned())
                })
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| DEFAULT_FOG_COLOR.to_owned());
            let out = sess
                .project_dir()
                .map(Path::to_path_buf)
                .unwrap_or_else(custom_skybox_fallback_root);
            (sess.map().clone(), fog, out)
        };
        let game_dir = self.resolve_empires_game_dir();
        self.set_63b_running(
            "Erzeuge detail.vbsp & Foliage-.rad".to_owned(),
            "Staging detail.vbsp & Foliage .rad".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-63b-stage".to_owned())
            .spawn(move || {
                let stock_vbsp = game_dir
                    .as_deref()
                    .and_then(|d| std::fs::read_to_string(d.join("detail.vbsp")).ok());
                let stock_sprites = game_dir
                    .as_deref()
                    .and_then(|d| std::fs::read(d.join("materials/detail/detailsprites.vtf")).ok());
                let result = write_paket_63b_world_assets(
                    &out_dir,
                    &map_snap,
                    &fog_color,
                    stock_vbsp.as_deref(),
                    stock_sprites.as_deref(),
                )
                .and_then(|st| write_foliage_rad(&out_dir, &map_snap).map(|(p, n)| (st, p, n)))
                .map_err(|e| e.to_string());
                let _ = tx.send(Task63bOutcome::AssetsStaged { out_dir, result });
            });
        self.track_63b_worker(spawn, rx, "DetailStage");
    }

    pub(crate) fn exec_cubemaps_63b(&mut self, run_bake: bool) {
        if self.worker_63b.is_some() {
            return;
        }
        let (hdr, ldr) = {
            let st = &self.ui_state.studio_42b.world_63b;
            (st.bake_hdr, st.bake_ldr)
        };
        let (map_name, proj_dir) = {
            let arc = self.backend().session();
            let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            (
                sanitize_map_name(&sess.resolved_release_config().map_name),
                sess.project_dir().map(Path::to_path_buf),
            )
        };
        let Some(game_dir) = self.resolve_empires_game_dir() else {
            let en = "Unavailable: no Empires folder found (choose it under Settings)".to_owned();
            let st = &mut self.ui_state.studio_42b.world_63b;
            st.cubemap_plan_summary = en.clone();
            st.status = World63bWorkerStatus::Done {
                summary_de: "Cubemaps: kein Empires-Ordner gefunden (unter Einstellungen wählen)"
                    .to_owned(),
                summary_en: en,
            };
            return;
        };
        let bsp_path = find_compiled_bsp_63b(&game_dir, proj_dir.as_deref(), &map_name)
            .unwrap_or_else(|| game_dir.join("maps").join(format!("{map_name}.bsp")));
        let (lde, len) = if run_bake {
            ("Backe Cubemaps (HDR/LDR)", "Baking cubemaps (HDR/LDR)")
        } else {
            ("Prüfe Cubemap-Plan", "Checking cubemap plan")
        };
        self.set_63b_running(lde.to_owned(), len.to_owned());
        let (tx, rx) = mpsc::channel();
        let spawn = thread::Builder::new()
            .name("omni-63b-cubemaps".to_owned())
            .spawn(move || {
                let plan = plan_cubemap_bake(&map_name, &game_dir, &bsp_path, hdr, ldr);
                if run_bake && plan.mode != CubemapBakeMode::Unavailable {
                    let result =
                        run_cubemap_bake(&plan, CUBEMAP_TIMEOUT_SECS).map_err(|e| e.to_string());
                    let _ = tx.send(Task63bOutcome::CubemapBaked { result });
                } else {
                    let _ = tx.send(Task63bOutcome::CubemapPlanned { plan });
                }
            });
        self.track_63b_worker(spawn, rx, "Cubemaps");
    }

    fn apply_63b_task_outcome(&mut self, msg: Task63bOutcome) {
        match msg {
            Task63bOutcome::PanoramaImported {
                path,
                root,
                auto_sync_atmo,
                result,
            } => self.handle_panorama_done(path, root, auto_sync_atmo, result),
            Task63bOutcome::AssetsStaged { out_dir, result } => match result {
                Ok((staged, _rad, rad_n)) => {
                    let sp = staged.budget.estimated_sprites;
                    let d = out_dir.display();
                    self.finish_63b_ok(
                        format!("detail.vbsp + Foliage-.rad erzeugt ({sp} Sprites, {rad_n} Modelle) -> {d}"),
                        format!("Staged detail.vbsp + Foliage .rad ({sp} sprites, {rad_n} models) -> {d}"),
                    );
                }
                Err(err) => self.finish_63b_err("DetailStage", err),
            },
            Task63bOutcome::CubemapPlanned { plan } => {
                let text = plan.display_text;
                let st = &mut self.ui_state.studio_42b.world_63b;
                st.cubemap_plan_summary = text.clone();
                st.status = World63bWorkerStatus::Done {
                    summary_de: format!("Cubemap-Plan: {text}"),
                    summary_en: format!("Cubemap plan: {text}"),
                };
                self.log_63b(
                    format!("Cubemap-Plan: {text}"),
                    format!("Cubemap plan: {text}"),
                );
            }
            Task63bOutcome::CubemapBaked { result } => match result {
                Ok(rep) => {
                    let s = format!(
                        "{}: HDR {}->{}, LDR {}->{} (ok={})",
                        rep.map_name,
                        rep.hdr_cubemaps_before,
                        rep.hdr_cubemaps_after,
                        rep.ldr_cubemaps_before,
                        rep.ldr_cubemaps_after,
                        rep.success
                    );
                    self.ui_state.studio_42b.world_63b.cubemap_plan_summary = s.clone();
                    if rep.success {
                        self.finish_63b_ok(
                            format!("Cubemaps gebacken: {s}"),
                            format!("Cubemaps baked: {s}"),
                        );
                    } else {
                        self.finish_63b_err(
                            "CubemapBake",
                            rep.error
                                .unwrap_or_else(|| "cubemap bake failed".to_owned()),
                        );
                    }
                }
                Err(err) => self.finish_63b_err("CubemapBake", err),
            },
        }
    }

    fn handle_panorama_done(
        &mut self,
        path: PathBuf,
        root: PathBuf,
        auto_sync_atmo: bool,
        result: Result<PanoramaConvertResult, String>,
    ) {
        let convert = match result {
            Ok(c) => c,
            Err(err) => return self.finish_63b_err("Panorama", err),
        };
        global_asset_catalog().register_custom_skybox_root(root);
        let apply_res = {
            let arc = self.backend().session();
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            if auto_sync_atmo {
                apply_panorama_atmosphere_to_session(
                    &mut sess,
                    &convert.skyname,
                    &convert.atmosphere,
                )
            } else {
                let props = BTreeMap::from([("skyname".to_owned(), convert.skyname.clone())]);
                sess.apply(&[Command::Set {
                    target: "world".to_owned(),
                    properties: props,
                    remove: Vec::new(),
                }])
                .map(|_| ())
            }
        };
        match apply_res {
            Ok(()) => {
                let st = &mut self.ui_state.studio_42b.world_63b;
                st.last_panorama_path = Some(path);
                st.skyname = convert.skyname.clone();
                self.schedule_asset_cache_reset();
                self.queue_project_synth_materials();
                let (sky, sz) = (&convert.skyname, convert.face_size);
                self.finish_63b_ok(
                    format!("Panorama `{sky}` ({sz}px) importiert & aktiv"),
                    format!("Imported panorama `{sky}` ({sz}px) & activated"),
                );
            }
            Err(err) => self.finish_63b_err("PanoramaApply", err),
        }
    }

    fn set_63b_running(&mut self, label_de: String, label_en: String) {
        self.ui_state.studio_42b.world_63b.status =
            World63bWorkerStatus::Running { label_de, label_en };
    }

    fn track_63b_worker(
        &mut self,
        spawn: std::io::Result<thread::JoinHandle<()>>,
        rx: mpsc::Receiver<Task63bOutcome>,
        tag: &str,
    ) {
        match spawn {
            Ok(_) => self.worker_63b = Some(Active63bTaskWorker { rx }),
            Err(err) => self.finish_63b_err(tag, format!("worker spawn failed: {err}")),
        }
    }

    fn resolve_empires_game_dir(&self) -> Option<PathBuf> {
        if let Some(ref summary) = self.ui_state.last_play_summary
            && let Some(ref deployed) = summary.deployed_bsp_path
            && let Some(dir) = deployed.parent().and_then(Path::parent)
            && dir.is_dir()
        {
            return Some(dir.to_path_buf());
        }
        discover_empires_game_dir()
    }
}
