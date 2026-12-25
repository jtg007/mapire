//! Outcome application & atomic session commits for Paket 7.3 off-lock background workers
//! (mirrors `host_actions_71a_apply.rs`).

use std::path::PathBuf;

use omni_session::{BspRescueCmd, Command};

use crate::gui::host_actions_73_workers::{Picker73Kind, Task73Outcome};
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub(crate) fn apply_73_outcome(&mut self, msg: Task73Outcome) {
        match msg {
            Task73Outcome::BspDecompiled { bsp_path, result } => match result {
                Ok((res, new_sess)) => {
                    self.install_decompiled_session_73(
                        *new_sess,
                        bsp_path,
                        res.output_vmf_path,
                        res.stats,
                    );
                }
                Err(e) => self.finish_73_err("DecompileBsp", e),
            },
            Task73Outcome::RescueAnalyzed {
                start_rev,
                report,
                phy_hulls,
            } => {
                if self.current_rev_73() != start_rev {
                    return self.report_73_stale("BSP-Rescue Analyse");
                }
                let n = report.findings.len();
                let st = &mut self.ui_state.studio_42b.rescue_73;
                st.rescue_report = Some(report);
                st.rescue_phy_hulls = phy_hulls;
                self.finish_73_ok(
                    format!("BSP-Rescue Analyse: {n} Befund(e)"),
                    format!("BSP Rescue analysis: {n} finding(s)"),
                );
            }
            Task73Outcome::RescueApplied {
                start_rev,
                options,
                phy_hulls,
                precomputed_spawn_origins,
                post_report,
            } => {
                let res = {
                    let arc = self.backend().session();
                    let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
                    if sess.revision() != start_rev {
                        return self.report_73_stale("BSP-Rescue");
                    }
                    let cmd = Command::ApplyBspRescue(Box::new(BspRescueCmd {
                        options,
                        phy_hulls,
                        precomputed_spawn_origins: Some(precomputed_spawn_origins),
                    }));
                    sess.apply(&[cmd]).map(|o| {
                        (
                            o.created_ids.len(),
                            o.modified_ids.len(),
                            o.deleted_ids.len(),
                        )
                    })
                };
                match res {
                    Ok((c, m, d)) => {
                        let remaining = post_report.findings.len();
                        self.ui_state.studio_42b.rescue_73.rescue_report = Some(post_report);
                        self.finish_73_ok(
                            format!("BSP-Rescue fertig (+{c}, ~{m}, -{d}) | {remaining} offen"),
                            format!("BSP Rescue done (+{c}, ~{m}, -{d}) | {remaining} remaining"),
                        );
                    }
                    Err(e) => self.finish_73_err("BSP-Rescue", e),
                }
            }
            Task73Outcome::NavVerified {
                start_rev,
                nav_path,
                result,
            } => {
                if self.current_rev_73() != start_rev {
                    return self.report_73_stale("VerifyNav");
                }
                match result {
                    Ok((report, ladders)) => {
                        let (areas, comps) = (report.area_count, report.component_count);
                        let st = &mut self.ui_state.studio_42b.rescue_73;
                        st.nav_path = Some(nav_path);
                        st.nav_report = Some(report);
                        st.nav_ladder_count = ladders;
                        self.finish_73_ok(
                            format!(".nav OK: {areas} Areas, {ladders} Ladders, {comps} Komp."),
                            format!(".nav OK: {areas} areas, {ladders} ladders, {comps} comp."),
                        );
                    }
                    Err(e) => self.finish_73_err("VerifyNav", e),
                }
            }
            Task73Outcome::ServerDeployed { result } => match result {
                Ok(dep) => {
                    let (count, name) = (dep.staged_files.len(), dep.map_name.clone());
                    self.ui_state.studio_42b.rescue_73.last_deploy = Some(dep);
                    self.finish_73_ok(
                        format!("Isoliert deployt: `{name}` ({count} Dateien)"),
                        format!("Deployed isolated: `{name}` ({count} files)"),
                    );
                }
                Err(e) => self.finish_73_err("DeployServer", e),
            },
            Task73Outcome::BotSmokeFinished { result } => match result {
                Ok(rep) => {
                    let (lvl, ok) = (format!("{:?}", rep.level), rep.success);
                    self.ui_state.studio_42b.rescue_73.last_smoke_report = Some(rep);
                    if ok {
                        self.finish_73_ok(
                            format!("Bot-Smoke bestanden: {lvl}"),
                            format!("Bot smoke passed: {lvl}"),
                        );
                    } else {
                        self.finish_73_err("BotSmoke", format!("level={lvl}"));
                    }
                }
                Err(e) => self.finish_73_err("BotSmoke", e),
            },
        }
    }

    pub(crate) fn apply_picker_73_path(&mut self, kind: Picker73Kind, path: PathBuf) {
        let st = &mut self.ui_state.studio_42b.rescue_73;
        match kind {
            Picker73Kind::BspFile => {
                st.bsp_path = Some(path.clone());
                if st.smoke_bsp_path.is_none() {
                    st.smoke_bsp_path = Some(path);
                }
            }
            Picker73Kind::NavFile => {
                st.nav_path = Some(path);
                st.nav_report = None;
            }
            Picker73Kind::DeployDir => st.deploy_dir = Some(path),
            Picker73Kind::SmokeBsp => st.smoke_bsp_path = Some(path),
        }
        self.bump_overlay();
    }

    fn current_rev_73(&self) -> u64 {
        let arc = self.backend().session();
        let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        sess.revision()
    }
}
