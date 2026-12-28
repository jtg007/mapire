//! Tells the agent where a map that is built from nothing stands and what comes next.

use omni_session::{BuildOrder, BuildStage, MapPlanEdit, run_checks_offlock};
use serde_json::{Value, json};

use crate::backend::LocalSessionBackend;

impl LocalSessionBackend {
    /// `None` for maps without a plan, such as imported and rescued ones.
    fn build_order(&self) -> Option<BuildOrder> {
        let (plan, map, players, grid) = {
            let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
            let meta = guard.metadata();
            let grid = meta.structural_grid_hu;
            (
                guard.map_plan()?.clone(),
                guard.map().clone(),
                meta.target_players,
                grid,
            )
        };
        let (at, _) = plan.early_stage(&map);
        let findings = if at < BuildStage::GroundPlan {
            Vec::new()
        } else {
            run_checks_offlock(&map, players, grid).findings
        };
        Some(plan.build_order(&map, &findings))
    }

    pub(crate) fn add_build_order(&self, answer: &mut Value) {
        if let Some(order) = self.build_order() {
            answer["build_order"] = json!(order);
        }
    }

    /// After a build: only while the core still has to be tried in the game.
    pub(crate) fn add_core_test_note(&self, answer: &mut Value) {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let waits = guard
            .map_plan()
            .is_some_and(|plan| plan.early_stage(guard.map()).0 == BuildStage::CoreTest);
        drop(guard);
        if waits {
            self.add_build_order(answer);
        }
    }

    /// Notes the plan for real, also while everything else is only shown as a preview.
    pub(crate) fn note_plan(&self, edits: Vec<MapPlanEdit>) {
        let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        for edit in edits {
            guard.edit_map_plan(edit);
        }
    }

    pub(crate) fn too_early_note(&self, commands: &Value) -> Option<String> {
        let guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        guard.map_plan()?.too_early(guard.map(), commands)
    }
}
