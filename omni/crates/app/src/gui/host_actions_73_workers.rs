//! Off-lock Paket 7.3 background workers: native `rfd` pickers, dedicated-server discovery
//! (separate slot), BSP -> VMF decompile+import, Rescue analyze/apply, `.nav` verify, atomic
//! deploy, and cancellable `srcds` bot-smoke.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

use omni_session::{
    BotSmokeReport, BotSmokeRequest, BspRescueOptions, BspRescueOutcome, BspRescueReport,
    DedicatedServerInstall, IsolatedDeployRequest, IsolatedDeployResult, NavVerificationReport,
    PhyModelHulls, Session, analyze_bsp_rescue_offlock, default_rescue_dir,
    deploy_isolated_server_offlock, discover_dedicated_server_summary, prepare_bsp_rescue_offlock,
    read_nav_file, rescue_bsp_to_project, run_isolated_bot_smoke_offlock_cancellable,
    sanitize_map_name, verify_nav_mesh_for_map,
};

use crate::gui::i18n::Lang;
use crate::gui::studio_73_state::Rescue73WorkerStatus;
use crate::gui::workspace_host::StudioHost;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Picker73Kind {
    BspFile,
    NavFile,
    DeployDir,
    SmokeBsp,
}

/// Non-blocking receiver for an off-thread `rfd::FileDialog` picker.
pub(crate) struct Active73FilePicker {
    pub(crate) rx: mpsc::Receiver<(Picker73Kind, Option<PathBuf>)>,
}

/// Dedicated receiver for lazy `srcds` discovery so user tasks never queue behind it.
pub(crate) struct Active73DiscoverWorker {
    pub(crate) rx: mpsc::Receiver<Option<DedicatedServerInstall>>,
}

/// Completed payload from an off-lock Paket 7.3 background worker.
pub(crate) enum Task73Outcome {
    BspRescued {
        bsp_path: PathBuf,
        result: Result<Box<(BspRescueOutcome, Session)>, String>,
    },
    RescueAnalyzed {
        start_rev: u64,
        report: BspRescueReport,
        phy_hulls: BTreeMap<String, PhyModelHulls>,
    },
    RescueApplied {
        start_rev: u64,
        options: BspRescueOptions,
        phy_hulls: BTreeMap<String, PhyModelHulls>,
        precomputed_spawn_origins: BTreeMap<String, String>,
        post_report: BspRescueReport,
    },
    NavVerified {
        start_rev: u64,
        nav_path: PathBuf,
        result: Result<(NavVerificationReport, usize), String>,
    },
    ServerDeployed {
        result: Result<IsolatedDeployResult, String>,
    },
    BotSmokeFinished {
        result: Result<BotSmokeReport, String>,
    },
}

/// Non-blocking receiver + cancellation token for an in-flight Paket 7.3 worker.
pub(crate) struct Active73TaskWorker {
    pub(crate) rx: mpsc::Receiver<Task73Outcome>,
    pub(crate) cancel: Arc<AtomicBool>,
}

/// Endings of the files the rescue can read.
const OLD_MAPS: &[&str] = &[
    "bsp", "BSP", "gma", "GMA", "wad", "WAD", "grp", "GRP", "map", "MAP",
];

impl StudioHost {
    pub(crate) fn has_73_background_work(&self) -> bool {
        self.picker_73.is_some() || self.discover_73.is_some() || self.worker_73.is_some()
    }

    pub(crate) fn abort_73_workers_for_document_switch(&mut self) {
        self.picker_73 = None;
        self.discover_73 = None;
        if let Some(w) = self.worker_73.take() {
            w.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn poll_73_workers(&mut self) -> bool {
        let mut changed = false;
        if let Some(picker) = self.picker_73.as_ref() {
            match picker.rx.try_recv() {
                Ok((kind, maybe_path)) => {
                    self.picker_73 = None;
                    changed = true;
                    if let Some(path) = maybe_path {
                        self.apply_picker_73_path(kind, path);
                    }
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.picker_73 = None;
                    changed = true;
                }
            }
        }
        if let Some(disc) = self.discover_73.as_ref() {
            match disc.rx.try_recv() {
                Ok(install) => {
                    self.discover_73 = None;
                    let st = &mut self.ui_state.studio_42b.rescue_73;
                    st.server_checked = true;
                    st.server_install = install;
                    changed = true;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.discover_73 = None;
                    self.ui_state.studio_42b.rescue_73.server_checked = true;
                    changed = true;
                }
            }
        }
        let outcome = match self.worker_73.as_ref() {
            Some(w) => match w.rx.try_recv() {
                Ok(msg) => Some(msg),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.worker_73 = None;
                    self.finish_73_err("Rescue73", "7.3 worker terminated unexpectedly");
                    return true;
                }
            },
            None => None,
        };
        if let Some(msg) = outcome {
            self.worker_73 = None;
            self.apply_73_outcome(msg);
            changed = true;
        }
        changed
    }

    pub(crate) fn exec_browse_picker_73(&mut self, kind: Picker73Kind) {
        let de = self.ui_state.lang == Lang::De;
        let (title, is_dir, exts): (&str, bool, &[&str]) = match (kind, de) {
            (Picker73Kind::BspFile, true) => (
                "Karte wählen (.bsp, .gma, .wad, .grp, .map)",
                false,
                OLD_MAPS,
            ),
            (Picker73Kind::BspFile, false) => (
                "Choose a Map (.bsp, .gma, .wad, .grp, .map)",
                false,
                OLD_MAPS,
            ),
            (Picker73Kind::NavFile, true) => ("Source .nav Datei wählen", false, &["nav", "NAV"]),
            (Picker73Kind::NavFile, false) => ("Choose Source .nav File", false, &["nav", "NAV"]),
            (Picker73Kind::DeployDir, true) => ("Server-Deploy-Ordner wählen", true, &[]),
            (Picker73Kind::DeployDir, false) => ("Choose Server Deploy Folder", true, &[]),
            (Picker73Kind::SmokeBsp, true) => ("Bot-Smoke .bsp wählen", false, &["bsp", "BSP"]),
            (Picker73Kind::SmokeBsp, false) => ("Choose Bot-Smoke .bsp", false, &["bsp", "BSP"]),
        };
        self.spawn_picker_73(kind, title, is_dir, exts);
    }

    /// Discovers a local Empires Dedicated Server installation in its own non-blocking slot.
    pub fn spawn_discover_server_73(&mut self) {
        if self.discover_73.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        if thread::Builder::new()
            .name("omni-73-discover".to_owned())
            .spawn(move || {
                let _ = tx.send(discover_dedicated_server_summary(None));
            })
            .is_ok()
        {
            self.discover_73 = Some(Active73DiscoverWorker { rx });
        }
    }

    /// Turns a `.bsp` into a repaired project of its own and opens it, completely off-lock.
    pub fn spawn_rescue_map_73(&mut self, bsp_path: PathBuf, project_dir: Option<PathBuf>) {
        if self.worker_73.is_some() {
            return self.report_73_busy("Map Rescue");
        }
        let Some(project_dir) = project_dir.or_else(|| default_rescue_dir(&bsp_path)) else {
            return self.finish_73_err("Map Rescue", "no folder for the new project found");
        };
        let choices = self.ui_state.studio_42b.rescue_73.rescue_choices.clone();
        let gui_ep = self.ipc_endpoint().map(str::to_owned);
        self.set_73_running("Rette die Karte".to_owned(), "Rescuing the map".to_owned());
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let spawn = thread::Builder::new()
            .name("omni-73-rescue-map".to_owned())
            .spawn(move || {
                let result = rescue_bsp_to_project(&bsp_path, &project_dir, &choices).map(
                    |(mut session, outcome)| {
                        if let Some(ep) = gui_ep {
                            let _ = session.set_owner_ipc_endpoint(Some(ep), false);
                        }
                        Box::new((outcome, session))
                    },
                );
                let _ = tx.send(Task73Outcome::BspRescued { bsp_path, result });
            });
        self.track_73_worker(spawn, rx, cancel, "Map Rescue");
    }

    /// Runs all 7 BSP-Rescue checks (with `.phy` hull collection) off the `Session` lock.
    pub fn spawn_analyze_rescue_73(&mut self) {
        if self.worker_73.is_some() {
            return self.report_73_busy("AnalyzeRescue");
        }
        let (map_snap, start_rev) = self.snapshot_map_and_rev_73();
        self.set_73_running(
            "Analysiere BSP-Rescue".to_owned(),
            "Analyzing BSP Rescue".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let spawn = thread::Builder::new()
            .name("omni-73-rescue".to_owned())
            .spawn(move || {
                let (report, phy_hulls) = analyze_bsp_rescue_offlock(&map_snap);
                let _ = tx.send(Task73Outcome::RescueAnalyzed {
                    start_rev,
                    report,
                    phy_hulls,
                });
            });
        self.track_73_worker(spawn, rx, cancel, "AnalyzeRescue");
    }

    /// Computes BSP-Rescue spawn lifts & post-report off-lock, then commits under lock without BVH.
    pub fn spawn_apply_bsp_rescue_73(&mut self, options: BspRescueOptions) {
        if self.worker_73.is_some() {
            return self.report_73_busy("BSP-Rescue");
        }
        let (map_snap, start_rev) = self.snapshot_map_and_rev_73();
        let phy_hulls = self.ui_state.studio_42b.rescue_73.rescue_phy_hulls.clone();
        self.set_73_running(
            "Wende BSP-Rescue an".to_owned(),
            "Applying BSP Rescue".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let spawn = thread::Builder::new()
            .name("omni-73-rescue-apply".to_owned())
            .spawn(move || {
                let (precomputed_spawn_origins, post_report) =
                    prepare_bsp_rescue_offlock(&map_snap, &phy_hulls, &options);
                let _ = tx.send(Task73Outcome::RescueApplied {
                    start_rev,
                    options,
                    phy_hulls,
                    precomputed_spawn_origins,
                    post_report,
                });
            });
        self.track_73_worker(spawn, rx, cancel, "BSP-Rescue");
    }

    /// Reads and verifies a Source `.nav` mesh against a map snapshot off-lock.
    pub fn spawn_verify_nav_73(&mut self, nav_path: PathBuf) {
        if self.worker_73.is_some() {
            return self.report_73_busy("VerifyNav");
        }
        self.ui_state.studio_42b.rescue_73.nav_path = Some(nav_path.clone());
        let (map_snap, start_rev) = self.snapshot_map_and_rev_73();
        self.set_73_running(
            "Prüfe .nav-Mesh".to_owned(),
            "Verifying .nav mesh".to_owned(),
        );
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let spawn = thread::Builder::new()
            .name("omni-73-nav".to_owned())
            .spawn(move || {
                let result = read_nav_file(&nav_path)
                    .map_err(|e| format!("failed to read nav `{}`: {e}", nav_path.display()))
                    .map(|nav| {
                        let ladders = nav.ladder_count;
                        (verify_nav_mesh_for_map(&nav, &map_snap), ladders)
                    });
                let _ = tx.send(Task73Outcome::NavVerified {
                    start_rev,
                    nav_path,
                    result,
                });
            });
        self.track_73_worker(spawn, rx, cancel, "VerifyNav");
    }

    /// Atomically deploys `.bsp` (and optional `.nav`) into an isolated server root off-lock.
    pub fn spawn_deploy_server_73(
        &mut self,
        bsp_path: PathBuf,
        target_root: PathBuf,
        map_name: String,
    ) {
        if self.worker_73.is_some() {
            return self.report_73_busy("DeployServer");
        }
        let nav_path = self.ui_state.studio_42b.rescue_73.nav_path.clone();
        self.ui_state.studio_42b.rescue_73.smoke_bsp_path = Some(bsp_path.clone());
        self.ui_state.studio_42b.rescue_73.deploy_dir = Some(target_root.clone());
        self.set_73_running(
            format!("Deploye `{map_name}` isoliert"),
            format!("Deploying `{map_name}` isolated"),
        );
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let spawn = thread::Builder::new()
            .name("omni-73-deploy".to_owned())
            .spawn(move || {
                let req = IsolatedDeployRequest {
                    target_root,
                    map_name,
                    bsp_path,
                    nav_path,
                    cfg_path: None,
                    overview_txt_path: None,
                    allow_overwrite_stock: false,
                };
                let result = deploy_isolated_server_offlock(&req);
                let _ = tx.send(Task73Outcome::ServerDeployed { result });
            });
        self.track_73_worker(spawn, rx, cancel, "DeployServer");
    }

    /// Runs a cancellable, isolated, timeout-guarded `srcds` bot-smoke verification off-lock.
    pub fn spawn_bot_smoke_73(&mut self) {
        if self.worker_73.is_some() {
            return self.report_73_busy("BotSmoke");
        }
        let st = &self.ui_state.studio_42b.rescue_73;
        let bsp_opt = st.smoke_bsp_path.clone().or_else(|| st.bsp_path.clone());
        let Some(bsp_path) = bsp_opt else {
            return self.finish_73_err("BotSmoke", "select a .bsp file first");
        };
        let raw_name = bsp_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("custom_map");
        let map_name = sanitize_map_name(raw_name);
        let (nav_path, deploy_root, bot_quota, timeout_seconds, server_opt) = (
            st.nav_path.clone(),
            st.deploy_dir.clone(),
            st.smoke_bot_quota.clamp(2, 16),
            st.smoke_timeout_s.clamp(15, 60),
            st.server_install.clone(),
        );
        self.set_73_running(
            format!("Bot-Smoke `{map_name}`"),
            format!("Bot smoke `{map_name}`"),
        );
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker_cancel = Arc::clone(&cancel);
        let spawn = thread::Builder::new()
            .name("omni-73-smoke".to_owned())
            .spawn(move || {
                let result = server_opt
                    .or_else(|| discover_dedicated_server_summary(None))
                    .ok_or_else(|| "no Empires Dedicated Server (srcds) found".to_owned())
                    .and_then(|server| {
                        run_isolated_bot_smoke_offlock_cancellable(
                            &BotSmokeRequest {
                                server,
                                map_name,
                                bsp_path,
                                nav_path,
                                deploy_root,
                                port: 27095,
                                bot_quota,
                                timeout_seconds,
                                allow_overwrite_stock: false,
                            },
                            &worker_cancel,
                        )
                    });
                let _ = tx.send(Task73Outcome::BotSmokeFinished { result });
            });
        self.track_73_worker(spawn, rx, cancel, "BotSmoke");
    }

    fn spawn_picker_73(&mut self, kind: Picker73Kind, title: &str, is_dir: bool, exts: &[&str]) {
        if self.picker_73.is_some() {
            return self.report_73_busy("Picker73");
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
            .name("omni-73-picker".to_owned())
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
            Ok(_) => self.picker_73 = Some(Active73FilePicker { rx }),
            Err(e) => self.finish_73_err("Picker73", format!("picker spawn failed: {e}")),
        }
    }

    fn snapshot_map_and_rev_73(&self) -> (omni_session::Map, u64) {
        let arc = self.backend().session();
        let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        (sess.map().clone(), sess.revision())
    }

    fn set_73_running(&mut self, label_de: String, label_en: String) {
        self.ui_state.studio_42b.rescue_73.status =
            Rescue73WorkerStatus::Running { label_de, label_en };
    }

    fn track_73_worker(
        &mut self,
        spawn: std::io::Result<thread::JoinHandle<()>>,
        rx: mpsc::Receiver<Task73Outcome>,
        cancel: Arc<AtomicBool>,
        tag: &str,
    ) {
        match spawn {
            Ok(_) => self.worker_73 = Some(Active73TaskWorker { rx, cancel }),
            Err(e) => self.finish_73_err(tag, format!("worker spawn failed: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_mcp::LocalSessionBackend;

    #[test]
    fn abort_73_workers_sets_cancel_flag_true() {
        let mut host = StudioHost::new(
            Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
            Lang::En,
        );
        let (_tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        host.worker_73 = Some(Active73TaskWorker {
            rx,
            cancel: Arc::clone(&cancel),
        });
        host.abort_73_workers_for_document_switch();
        assert!(cancel.load(Ordering::Relaxed));
        assert!(host.worker_73.is_none());
    }
}
