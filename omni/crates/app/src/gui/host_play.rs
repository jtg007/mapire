//! Background native compile/launch worker with live log streaming and real process-tree
//! cancellation for [`StudioHost`] (`BAUPLAN.md` Paket 3.3).

use std::sync::mpsc;
use std::thread;

use omni_session::{
    CompileCancelToken, CompileProgressEvent, LeakSummary, PlayRequest, PlaySummary,
};

use crate::gui::i18n::Lang;
use crate::gui::workspace_host::StudioHost;

const MAX_COMPILE_LOG_LINES: usize = 2_000;

pub(crate) enum PlayWorkerMsg {
    Progress(CompileProgressEvent),
    Finished(Box<Result<(PlaySummary, Option<LeakSummary>), String>>),
}

pub(crate) struct ActivePlayWorker {
    pub(crate) cancel: CompileCancelToken,
    pub(crate) rx: mpsc::Receiver<PlayWorkerMsg>,
    pub(crate) handle: Option<thread::JoinHandle<()>>,
}

impl Drop for ActivePlayWorker {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(handle) = self.handle.take() {
            // Ensure `terminate_process_tree` runs before window/process exit so compiler
            // children in isolated process groups are never orphaned.
            let _ = handle.join();
        }
    }
}

impl StudioHost {
    /// Exports a staged `.vmf` snapshot (or Cordon-sliced `.vmf`) under `< 5 ms` lock and
    /// executes native VBSP/VVIS/VRAD + Auto-Pakfile + telemetry + optional Empires launch on a
    /// worker thread **completely outside** the `Session` mutex with live log streaming.
    pub(crate) fn spawn_play_worker(&mut self, req: PlayRequest) {
        if self.play_worker.is_some() {
            return;
        }
        let profile_label = req.effective_profile().as_str().to_owned();
        let job = {
            let sess_arc = self.backend().session();
            let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            match sess.prepare_play_job(&req) {
                Ok(j) => j,
                Err(err) => {
                    let prefix = if self.ui_state.lang == Lang::De {
                        "Compile-Fehler"
                    } else {
                        "Compile error"
                    };
                    self.push_compile_log(format!("{prefix}: {err}"));
                    self.open_log_shelf();
                    return;
                }
            }
        };

        let header = if self.ui_state.lang == Lang::De {
            format!("--- Kompilierung gestartet ({profile_label}) ---")
        } else {
            format!("--- Compile started ({profile_label}) ---")
        };
        self.push_compile_log(header);
        self.ui_state.compile_running = true;
        self.ui_state.compile_stage = Some("vbsp".to_owned());

        let cancel = CompileCancelToken::new();
        let worker_cancel = cancel.clone();
        let (tx, rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let tx_ev = tx.clone();
            let res = job
                .run_streaming(&worker_cancel, &move |ev| {
                    let _ = tx_ev.send(PlayWorkerMsg::Progress(ev));
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(PlayWorkerMsg::Finished(Box::new(res)));
        });
        self.play_worker = Some(ActivePlayWorker {
            cancel,
            rx,
            handle: Some(handle),
        });
    }

    /// Cancels and detaches any running compile worker when switching documents so late results
    /// from the previous map can never corrupt the newly opened map.
    pub(crate) fn abort_play_worker_for_document_switch(&mut self) {
        if let Some(worker) = self.play_worker.take() {
            worker.cancel.cancel();
            // Drop `worker` (which joins & ensures `terminate_process_tree` finishes cleanly).
            drop(worker);
        }
        self.ui_state.compile_running = false;
        self.ui_state.compile_stage = None;
        self.ui_state.last_play_summary = None;
        self.ui_state.compile_lightmap_budget_cache = None;
    }

    /// Cooperatively cancels the active compiler process tree cleanly (POSIX `kill(-pgid)` /
    /// Windows `taskkill /T /F`).
    pub(crate) fn cancel_play_worker(&mut self) {
        if let Some(worker) = &self.play_worker
            && !worker.cancel.is_cancelled()
        {
            worker.cancel.cancel();
            let msg = if self.ui_state.lang == Lang::De {
                "Kompilierung wird abgebrochen..."
            } else {
                "Cancelling compile..."
            };
            self.push_compile_log(msg.to_owned());
        }
    }

    /// Drains all live progress events and handles compile completion without blocking the UI.
    pub(crate) fn poll_play_worker(&mut self) -> bool {
        let mut changed = false;
        let mut events = Vec::new();
        let mut finished_result: Option<Result<(PlaySummary, Option<LeakSummary>), String>> = None;
        let mut disconnected = false;

        if let Some(worker) = &self.play_worker {
            loop {
                match worker.rx.try_recv() {
                    Ok(PlayWorkerMsg::Progress(ev)) => {
                        changed = true;
                        events.push(ev);
                    }
                    Ok(PlayWorkerMsg::Finished(res)) => {
                        changed = true;
                        finished_result = Some(*res);
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        for ev in events {
            self.handle_compile_progress(ev);
        }

        if finished_result.is_some() || disconnected {
            self.play_worker = None;
            self.ui_state.compile_running = false;
            self.ui_state.compile_stage = None;
            self.scene_version += 1;
            changed = true;
        }

        if let Some(res) = finished_result {
            self.apply_finished_play_result(res);
        }

        changed
    }

    fn handle_compile_progress(&mut self, event: CompileProgressEvent) {
        match event {
            CompileProgressEvent::StageStarted {
                stage,
                index,
                total,
            } => {
                self.ui_state.compile_stage = Some(stage.clone());
                self.push_compile_log(format!("[{}/{}] === {stage} ===", index + 1, total));
            }
            CompileProgressEvent::LogLine { stage, line, .. } => {
                self.ui_state.compile_stage = Some(stage);
                self.push_compile_log(line);
            }
            CompileProgressEvent::StageFinished {
                stage,
                success,
                elapsed_ms,
            } => {
                let status = if success { "ok" } else { "failed" };
                self.push_compile_log(format!(
                    "=== {stage} {status} ({:.2}s) ===",
                    elapsed_ms as f64 / 1000.0
                ));
            }
        }
    }

    fn apply_finished_play_result(
        &mut self,
        res: Result<(PlaySummary, Option<LeakSummary>), String>,
    ) {
        let de = self.ui_state.lang == Lang::De;
        match res {
            Ok((summary, leak)) => {
                {
                    let sess_arc = self.backend().session();
                    let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
                    sess.apply_play_outcome(&summary, leak);
                    self.sync_revision_from(&sess);
                }
                let headline = if summary.cancelled {
                    if de {
                        "Kompilierung vom Nutzer abgebrochen.".to_owned()
                    } else {
                        "Compile cancelled by user.".to_owned()
                    }
                } else if summary.hotpatched {
                    if de {
                        format!(
                            "Entity-Hotpatch: {} Entities in {} ms (gestartet={})",
                            summary.entities_patched, summary.hotpatch_ms, summary.launched
                        )
                    } else {
                        format!(
                            "Entity hotpatch: {} entities in {} ms (launched={})",
                            summary.entities_patched, summary.hotpatch_ms, summary.launched
                        )
                    }
                } else if de {
                    format!(
                        "Kompilierung ({}): ok={}, Leck={}, Pakfile={} Dateien, gestartet={}",
                        summary.profile,
                        summary.success,
                        summary.leaked,
                        summary.packed_assets.len(),
                        summary.launched
                    )
                } else {
                    format!(
                        "Compile ({}): success={}, leaked={}, pakfile={} files, launched={}",
                        summary.profile,
                        summary.success,
                        summary.leaked,
                        summary.packed_assets.len(),
                        summary.launched
                    )
                };
                self.push_compile_log(headline);
                for diag in &summary.diagnostics {
                    self.push_compile_log(diag.clone());
                }
                if summary.leaked {
                    let msg_de = summary
                        .leak_de
                        .clone()
                        .unwrap_or_else(|| "Leck erkannt.".to_owned());
                    let msg_en = summary
                        .leak_en
                        .clone()
                        .unwrap_or_else(|| "Leak detected.".to_owned());
                    self.ui_state.leak_banner = Some((msg_de, msg_en));
                } else if summary.success {
                    self.ui_state.leak_banner = None;
                }
                self.ui_state.last_play_summary = Some(summary);
            }
            Err(err) => {
                let prefix = if de {
                    "Compile-Fehler"
                } else {
                    "Compile error"
                };
                self.push_compile_log(format!("{prefix}: {err}"));
            }
        }
    }

    fn push_compile_log(&mut self, line: String) {
        self.ui_state.compile_log.push(line);
        if self.ui_state.compile_log.len() > MAX_COMPILE_LOG_LINES {
            let overflow = self.ui_state.compile_log.len() - MAX_COMPILE_LOG_LINES;
            self.ui_state.compile_log.drain(0..overflow);
        }
    }
}
