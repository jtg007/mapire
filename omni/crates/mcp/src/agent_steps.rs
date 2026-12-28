//! What the agent just did and where, so the window can show it while it happens.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::Mutex;

use omni_session::{ApplySummary, Map};

const MAX_WAITING_STEPS: usize = 16;
const MAX_SPOTS: usize = 24;
/// Half size of the marker around objects without a volume.
const POINT_HALF_HU: f64 = 24.0;

/// Corners `(min, max)` of something the agent touched.
pub type Spot = ([f64; 3], [f64; 3]);

/// One finished tool call.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentStep {
    pub tool: String,
    pub created: usize,
    pub modified: usize,
    pub deleted: usize,
    pub undone: usize,
    /// Most common kind among new objects, empty for plain blocks.
    pub main_kind: String,
    /// Touched places, at most 24.
    pub spots: Vec<Spot>,
    /// Around everything touched.
    pub around: Option<Spot>,
    pub failed: bool,
}

/// Steps the window has not shown yet.
#[derive(Debug, Default)]
pub(crate) struct AgentSteps(Mutex<VecDeque<AgentStep>>);

impl AgentSteps {
    pub(crate) fn push(&self, step: AgentStep) {
        let mut steps = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if steps.len() == MAX_WAITING_STEPS {
            steps.pop_front();
        }
        steps.push_back(step);
    }

    pub(crate) fn take(&self) -> Vec<AgentStep> {
        let mut steps = self.0.lock().unwrap_or_else(|e| e.into_inner());
        steps.drain(..).collect()
    }
}

impl AgentStep {
    pub(crate) fn of_apply(map: &Map, applied: &ApplySummary) -> Self {
        let ids = |list: &[String]| list.iter().cloned().collect::<HashSet<_>>();
        let (created, modified) = (ids(&applied.created_ids), ids(&applied.modified_ids));
        let mut step = Self {
            tool: "apply".to_owned(),
            created: applied.created_ids.len(),
            modified: applied.modified_ids.len(),
            deleted: applied.deleted_ids.len(),
            undone: applied.undone,
            ..Self::default()
        };
        for block in &map.blocks {
            if (created.contains(&block.id) || modified.contains(&block.id))
                && let Ok(b) = block.bounds()
            {
                step.add_spot((b.min.to_array(), b.max.to_array()));
            }
        }
        let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
        for entity in &map.entities {
            let new = created.contains(&entity.id);
            if new {
                *kinds.entry(entity.classname.as_str()).or_default() += 1;
            }
            if !new && !modified.contains(&entity.id) {
                continue;
            }
            for b in entity.blocks.iter().filter_map(|b| b.bounds().ok()) {
                step.add_spot((b.min.to_array(), b.max.to_array()));
            }
            if entity.blocks.is_empty()
                && let Some(at) = entity.origin()
            {
                let low = (at - POINT_HALF_HU).to_array();
                step.add_spot((low, (at + POINT_HALF_HU).to_array()));
            }
        }
        let most = kinds.into_iter().max_by_key(|(_, count)| *count);
        step.main_kind = most.map(|(kind, _)| kind.to_owned()).unwrap_or_default();
        step
    }

    fn add_spot(&mut self, spot: Spot) {
        if !spot.0.iter().chain(&spot.1).all(|v| v.is_finite()) {
            return;
        }
        let around = self.around.get_or_insert(spot);
        for axis in 0..3 {
            around.0[axis] = around.0[axis].min(spot.0[axis]);
            around.1[axis] = around.1[axis].max(spot.1[axis]);
        }
        if self.spots.len() < MAX_SPOTS {
            self.spots.push(spot);
        }
    }
}
