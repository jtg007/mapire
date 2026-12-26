//! Read-only unified optimization audit aggregating all 10 Source & Empires optimization dimensions.

use serde::{Deserialize, Serialize};

use crate::hill_blockers::{HILL_CORE_PREFIX, HILL_HINT_NAME, HillState, hill_state};
use crate::lightmap_budget::{
    LightmapBudgetEstimate, LightmapQualityPreset, estimate_map_lightmap_budget,
};
use crate::map_opt_cull::fix_occluder_edge_faces;
use crate::map_opt_cull_faces::{
    MaterialBatchReport, analyze_material_and_prop_batching, find_unseen_faces_for_nodraw,
    plan_raycast_prop_fades,
};
use crate::map_opt_terrain::{
    distinct_expensive_water_heights, plan_adaptive_displacement_lod, plan_prop_physics_diet,
    plan_trim_buried_water,
};
use crate::map_opt_vis::{
    MANUAL_HILL_CORE_PREFIX, VisPassConfig, evaluate_vis_plane_benefit, is_choke_hint_block,
    plan_vis_pass,
};
use crate::map_opt_vis_manual::detect_poking_vis_cores;
use crate::model::Map;

/// Complete optimization snapshot displayed in the Optimization Panel & MCP `check(focus:"optimization")`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MapOptimizationAudit {
    pub hill_state: String,
    pub current_plane_z: Option<f64>,
    pub optimal_plane_z: Option<f64>,
    pub hidden_valley_pairs_pct: f64,
    pub auto_core_count: usize,
    pub manual_core_count: usize,
    pub poking_core_ids: Vec<String>,
    pub choke_hint_count: usize,
    pub suggested_choke_hints: usize,
    pub viscluster_count: usize,
    pub oversized_single_viscluster: bool,
    pub unseen_face_count: usize,
    pub tightenable_prop_fades: usize,
    pub solid_diet_props: usize,
    pub occluder_count: usize,
    pub bad_occluder_edge_ids: Vec<String>,
    pub rare_material_count: usize,
    pub rare_prop_model_count: usize,
    pub material_batch: MaterialBatchReport,
    pub trimmable_water_ids: Vec<String>,
    pub buried_water_pct: f64,
    pub distinct_water_heights: usize,
    pub reducible_power3_tiles: usize,
    pub triangles_saved_est: usize,
    pub outer_disp_coll_strippable: usize,
    pub lightmap_budget: LightmapBudgetEstimate,
}

/// Computes the deterministic read-only [`MapOptimizationAudit`] for `map`.
pub fn audit_map_optimization(map: &Map) -> MapOptimizationAudit {
    let h_state = match hill_state(map) {
        HillState::Fine => "fine",
        HillState::Empty => "empty",
        HillState::Outdated => "outdated",
    }
    .to_owned();
    let current_plane_z = map
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some(HILL_HINT_NAME))
        .and_then(|b| b.bounds().ok().map(|bb| bb.min.z));
    let (optimal_plane_z, hidden_valley_pairs_pct) =
        evaluate_vis_plane_benefit(map, None).map_or((None, 0.0), |(z, pct)| (Some(z), pct));

    let auto_core_count = map
        .blocks
        .iter()
        .filter(|b| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with(HILL_CORE_PREFIX))
        })
        .count();
    let manual_core_count = map
        .blocks
        .iter()
        .filter(|b| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with(MANUAL_HILL_CORE_PREFIX))
        })
        .count();
    let poking_core_ids: Vec<String> = detect_poking_vis_cores(map, 8.0)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let choke_hint_count = map.blocks.iter().filter(|b| is_choke_hint_block(b)).count();
    let suggested_choke_hints = if choke_hint_count == 0 {
        plan_vis_pass(map, &VisPassConfig::default())
            .choke_hints
            .len()
    } else {
        0
    };

    let visclusters: Vec<_> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("func_viscluster"))
        .collect();
    let viscluster_count = visclusters.len();
    let oversized_single_viscluster = viscluster_count == 1
        && visclusters[0].blocks.iter().any(|b| {
            b.bounds()
                .is_ok_and(|bb| bb.size().x > 12_288.0 && bb.size().y > 12_288.0)
        });

    let unseen_face_count = find_unseen_faces_for_nodraw(map).len();
    let tightenable_prop_fades = plan_raycast_prop_fades(map, None).len();
    let solid_diet_props = plan_prop_physics_diet(map).len();
    let occluder_count = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("func_occluder"))
        .count();
    let bad_occluder_edge_ids: Vec<String> = fix_occluder_edge_faces(map)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let material_batch = analyze_material_and_prop_batching(map, 2);
    let rare_material_count = material_batch.rare_materials.len();
    let rare_prop_model_count = material_batch.rare_prop_models.len();

    let water_plan = plan_trim_buried_water(map, 256.0);
    let distinct_water_heights = distinct_expensive_water_heights(map).len();
    let disp_plan = plan_adaptive_displacement_lod(map, 6.0, true);
    let lightmap_budget = estimate_map_lightmap_budget(map, LightmapQualityPreset::KeepManual);

    MapOptimizationAudit {
        hill_state: h_state,
        current_plane_z,
        optimal_plane_z,
        hidden_valley_pairs_pct,
        auto_core_count,
        manual_core_count,
        poking_core_ids,
        choke_hint_count,
        suggested_choke_hints,
        viscluster_count,
        oversized_single_viscluster,
        unseen_face_count,
        tightenable_prop_fades,
        solid_diet_props,
        occluder_count,
        bad_occluder_edge_ids,
        rare_material_count,
        rare_prop_model_count,
        material_batch,
        trimmable_water_ids: water_plan.removed_block_ids,
        buried_water_pct: water_plan.buried_pct,
        distinct_water_heights,
        reducible_power3_tiles: disp_plan.downgraded_tiles,
        triangles_saved_est: disp_plan.triangles_saved,
        outer_disp_coll_strippable: disp_plan.flags_updated_tiles,
        lightmap_budget,
    }
}
