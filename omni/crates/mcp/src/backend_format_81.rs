//! Compact JSON formatters and `<= 1,680`-char budget guards for Paket 8.1 `find` & `check` modes.

use omni_session::{
    AutoFixSummary, CheckFocus, CheckReport, EconomyQuerySummary, FindQuery, IoAuditReport,
    IoSimResult, Map, MapOptimizationAudit, RescueQuerySummary, SpatialHit, SurfaceSample,
    TacticsQuerySummary, TerrainQuerySummary, audit_map_optimization_offlock,
    economy_query_summary_offlock, raycast_map_offlock, rescue_query_summary_offlock,
    sample_surface_offlock, tactics_query_summary_offlock, terrain_query_summary_offlock,
};
use serde_json::{Value, json};

use crate::backend_format::{MAX_CHECK_JSON_CHARS, compact_simulation_json, truncate_str};
use crate::error::McpBridgeError;

const DEFAULT_RAYCAST_MAX_DIST_HU: f64 = 16_384.0;

fn round2(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn round1(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10.0).round() / 10.0
    } else {
        0.0
    }
}

fn round3_vec(p: [f64; 3]) -> [f64; 3] {
    [round2(p[0]), round2(p[1]), round2(p[2])]
}

fn round1_opt(v: Option<f64>) -> Value {
    v.map_or(Value::Null, |x| json!(round1(x)))
}

fn round2_opt(v: Option<f64>) -> Value {
    v.map_or(Value::Null, |x| json!(round2(x)))
}

fn json_len(val: &Value) -> usize {
    serde_json::to_string(val).map_or(usize::MAX, |s| s.len())
}

pub(crate) fn format_raycast_find_offlock(
    map: &Map,
    selection: &[String],
    query: &FindQuery,
) -> Result<(Value, String), McpBridgeError> {
    let from = query.from.ok_or_else(|| {
        McpBridgeError::Protocol(
            "find(mode:\"raycast\") requires `from: [x, y, z]` and either `dir` or `to`".to_owned(),
        )
    })?;
    let (dir, inferred_dist) = if let Some(d) = query.dir {
        (d, DEFAULT_RAYCAST_MAX_DIST_HU)
    } else if let Some(to) = query.to {
        let d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if !len.is_finite() || len <= 1e-9 {
            return Err(McpBridgeError::Protocol(
                "find(mode:\"raycast\") `to` must differ from `from`".to_owned(),
            ));
        }
        (d, len)
    } else {
        return Err(McpBridgeError::Protocol(
            "find(mode:\"raycast\") requires either `dir` or `to`".to_owned(),
        ));
    };
    let max_dist = query.max_dist.unwrap_or(inferred_dist);
    let hit = raycast_map_offlock(map, from, dir, max_dist, query.include_tools)
        .map_err(McpBridgeError::Protocol)?;
    let summary = match &hit {
        Some(h) => format!("hit {} at {:.1} HU", h.id, h.distance_hu),
        None => "raycast miss".to_owned(),
    };
    let mut val = json!({
        "mode": "raycast",
        "hit": hit.is_some(),
        "from": round3_vec(from),
        "result": hit.as_ref().map(compact_hit_json),
        "selection": selection,
    });
    enforce_json_cap(&mut val, MAX_CHECK_JSON_CHARS);
    Ok((val, summary))
}

pub(crate) fn format_surface_find_offlock(
    map: &Map,
    selection: &[String],
    query: &FindQuery,
) -> Result<(Value, String), McpBridgeError> {
    let Some(at) = query.at.as_deref() else {
        return Err(McpBridgeError::Protocol(
            "find(mode:\"surface\") requires `at: [x, y]` or `[x, y, z]`".to_owned(),
        ));
    };
    let (x, y, start_z) = match at {
        [x, y] => (*x, *y, None),
        [x, y, z] => (*x, *y, Some(*z)),
        _ => {
            return Err(McpBridgeError::Protocol(
                "find(mode:\"surface\") `at` must have 2 or 3 numbers".to_owned(),
            ));
        }
    };
    let sample = sample_surface_offlock(map, x, y, start_z).map_err(McpBridgeError::Protocol)?;
    let summary = match sample.ground_z {
        Some(z) => format!("surface z={z:.1}"),
        None => "surface none".to_owned(),
    };
    let mut val = json!({
        "mode": "surface",
        "at": [round2(x), round2(y)],
        "sample": compact_surface_json(&sample),
        "selection": selection,
    });
    enforce_json_cap(&mut val, MAX_CHECK_JSON_CHARS);
    Ok((val, summary))
}

fn compact_hit_json(h: &SpatialHit) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("kind".to_owned(), json!(h.kind));
    obj.insert("id".to_owned(), json!(h.id));
    if let Some(fi) = h.face_index {
        obj.insert("face_index".to_owned(), json!(fi));
    }
    if let Some(mat) = &h.material {
        obj.insert("material".to_owned(), json!(truncate_str(mat, 64)));
    }
    if let Some(cls) = &h.classname {
        obj.insert("classname".to_owned(), json!(cls));
    }
    obj.insert("pos".to_owned(), json!(round3_vec(h.position)));
    obj.insert("normal".to_owned(), json!(round3_vec(h.normal)));
    obj.insert("dist_hu".to_owned(), json!(round2(h.distance_hu)));
    obj.insert("slope_deg".to_owned(), json!(round1(h.slope_deg)));
    obj.insert("walkable".to_owned(), json!(h.walkable));
    obj.insert("vehicle_passable".to_owned(), json!(h.vehicle_passable));
    Value::Object(obj)
}

fn compact_surface_json(s: &SurfaceSample) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("ground_z".to_owned(), round2_opt(s.ground_z));
    if let Some(n) = s.normal {
        obj.insert("normal".to_owned(), json!(round3_vec(n)));
    }
    if let Some(deg) = s.slope_deg {
        obj.insert("slope_deg".to_owned(), json!(round1(deg)));
    }
    obj.insert("walkable".to_owned(), json!(s.walkable));
    obj.insert("vehicle_passable".to_owned(), json!(s.vehicle_passable));
    if let Some(id) = &s.hit_id {
        obj.insert("hit_id".to_owned(), json!(id));
    }
    if let Some(kind) = s.hit_kind {
        obj.insert("hit_kind".to_owned(), json!(kind));
    }
    if let Some(mat) = &s.material {
        obj.insert("material".to_owned(), json!(truncate_str(mat, 64)));
    }
    if let Some(wz) = s.water_z {
        obj.insert("water_z".to_owned(), json!(round2(wz)));
        obj.insert("water_depth_hu".to_owned(), round2_opt(s.water_depth_hu));
        if let Some(fc) = &s.ford_class {
            obj.insert("ford_class".to_owned(), json!(fc));
        }
    }
    if let Some(cz) = s.ceiling_z {
        obj.insert("ceiling_z".to_owned(), json!(round2(cz)));
        obj.insert("clearance_hu".to_owned(), round2_opt(s.clearance_hu));
    }
    Value::Object(obj)
}

pub(crate) fn format_focused_check(
    focus: CheckFocus,
    map: &Map,
    report: Option<&CheckReport>,
    io_audit: Option<&IoAuditReport>,
    simulation: Option<&IoSimResult>,
    applied_fix: Option<&AutoFixSummary>,
    selection: &[String],
) -> (Value, String) {
    let (mut val, summary) = match focus {
        CheckFocus::Terrain => {
            let t = terrain_query_summary_offlock(map);
            (
                json!({
                    "focus": "terrain",
                    "terrain": compact_terrain_json(&t),
                    "selection": selection,
                }),
                format!(
                    "terrain: {} disp, {} water",
                    t.displacements, t.water_volumes
                ),
            )
        }
        CheckFocus::Tactics => {
            let tac = tactics_query_summary_offlock(map);
            (
                json!({
                    "focus": "tactics",
                    "tactics": compact_tactics_json(&tac),
                    "selection": selection,
                }),
                format!(
                    "tactics: {}/{} build, {} roof",
                    tac.buildable_cells, tac.total_build_cells, tac.roof_exploits
                ),
            )
        }
        CheckFocus::Economy => {
            let eco = economy_query_summary_offlock(map);
            (
                json!({
                    "focus": "economy",
                    "economy": compact_economy_json(&eco),
                    "selection": selection,
                }),
                format!(
                    "economy: BE {:.1}/s vs NF {:.1}/s ({} nodes)",
                    eco.be_res_s, eco.nf_res_s, eco.total_nodes
                ),
            )
        }
        CheckFocus::Io => {
            let io_audit = io_audit.expect("io audit computed for io focus");
            let mut obj = json!({
                "focus": "io",
                "io_edges": io_audit.edge_count,
                "io_broken": io_audit.broken_targets.len(),
                "io_cycles": io_audit.zero_delay_cycles.len(),
                "broken_sample": io_audit.broken_targets.iter().take(4)
                    .map(|b| truncate_str(&format!("{}.{}->{}", b.from_entity_id, b.output, b.target), 64))
                    .collect::<Vec<_>>(),
                "selection": selection,
            });
            if let Some(sim) = simulation
                && let Some(m) = obj.as_object_mut()
            {
                m.insert("simulation".to_owned(), compact_simulation_json(sim));
            }
            let sum = format!(
                "io: {} edges, {} broken, {} cycles",
                io_audit.edge_count,
                io_audit.broken_targets.len(),
                io_audit.zero_delay_cycles.len()
            );
            (obj, sum)
        }
        CheckFocus::Rescue => {
            let res = rescue_query_summary_offlock(map);
            (
                json!({
                    "focus": "rescue",
                    "rescue": compact_rescue_json(&res),
                    "selection": selection,
                }),
                format!("rescue: {} finding(s)", res.total_findings),
            )
        }
        CheckFocus::Optimization => {
            let opt = audit_map_optimization_offlock(map);
            (
                json!({
                    "focus": "optimization",
                    "optimization": compact_opt_json(&opt),
                    "selection": selection,
                }),
                format!(
                    "opt: vis={}, unseen={}, fades={}, disp_p2={}",
                    opt.hill_state,
                    opt.unseen_face_count,
                    opt.tightenable_prop_fades,
                    opt.reducible_power3_tiles
                ),
            )
        }
        CheckFocus::All => {
            let report = report.expect("report computed for all focus");
            let io_audit = io_audit.expect("io audit computed for all focus");
            let t = terrain_query_summary_offlock(map);
            let tac = tactics_query_summary_offlock(map);
            let eco = economy_query_summary_offlock(map);
            let res = rescue_query_summary_offlock(map);
            let opt = audit_map_optimization_offlock(map);
            let v = json!({
                "focus": "all",
                "overall": report.overall,
                "players": report.target_players,
                "free_edicts": report.headroom.free_edicts,
                "est_veh": report.headroom.estimated_buildable_vehicles,
                "findings": report.findings.len(),
                "terrain": {
                    "disp": t.displacements,
                    "p": t.powers,
                    "h": [round1_opt(t.height_min), round1_opt(t.height_max)],
                    "slope_max": round1(t.max_slope_deg),
                    "walk_pct": round1(t.walkable_pct),
                    "water": t.water_volumes,
                    "drown": t.ford_drown,
                },
                "tactics": {
                    "build": [tac.buildable_cells, tac.total_build_cells],
                    "roof": tac.roof_exploits,
                    "rush_s": [round1_opt(tac.rush_be_to_nf_s), round1_opt(tac.rush_nf_to_be_s)],
                    "arty_hit": tac.arty_can_shell_base,
                    "los": tac.direct_sightlines,
                    "pockets": tac.isolated_pockets,
                    "sym": tac.symmetric,
                },
                "economy": {
                    "res_s": [round1(eco.be_res_s), round1(eco.nf_res_s)],
                    "nodes": eco.total_nodes,
                    "asym_pct": round1(eco.asymmetry_pct),
                    "bal": eco.balanced,
                },
                "io": {
                    "edges": io_audit.edge_count,
                    "broken": io_audit.broken_targets.len(),
                    "cycles": io_audit.zero_delay_cycles.len(),
                },
                "rescue": {
                    "total": res.total_findings,
                    "p4": res.power4_count,
                    "banned": res.banned_props,
                    "fog": res.needs_farz_fix,
                    "sky": res.needs_sky_camera_sync,
                    "stuck": res.stuck_spawns,
                },
                "opt": {
                    "vis": opt.hill_state,
                    "hide_pct": round1(opt.hidden_valley_pairs_pct),
                    "unseen": opt.unseen_face_count,
                    "fades": opt.tightenable_prop_fades,
                    "solid0": opt.solid_diet_props,
                    "water_trim": opt.trimmable_water_ids.len(),
                    "disp_p2": opt.reducible_power3_tiles,
                },
                "selection": selection,
            });
            let sum = format!(
                "all: {:?} ({} findings, {} rescue)",
                report.overall,
                report.findings.len(),
                res.total_findings
            );
            (v, sum)
        }
        CheckFocus::Rules => unreachable!("rules focus uses compact_check_json"),
    };
    if let Some(fx) = applied_fix
        && let Some(obj) = val.as_object_mut()
    {
        obj.insert("auto_fixed".to_owned(), json!(fx.applied_codes));
        obj.insert("fix_commands".to_owned(), json!(fx.commands_run));
    }
    if let Some(sim) = simulation {
        let total_findings = report.map_or(0, |r| r.findings.len());
        crate::backend_format::enforce_check_budget(&mut val, sim, total_findings);
    }
    enforce_json_cap(&mut val, MAX_CHECK_JSON_CHARS);
    (val, summary)
}

fn compact_terrain_json(t: &TerrainQuerySummary) -> Value {
    json!({
        "displacements": t.displacements,
        "powers": t.powers,
        "height_min": round1_opt(t.height_min),
        "height_max": round1_opt(t.height_max),
        "max_slope_deg": round1(t.max_slope_deg),
        "avg_slope_deg": round1(t.avg_slope_deg),
        "walkable_pct": round1(t.walkable_pct),
        "water_volumes": t.water_volumes,
        "ford": {
            "shallow": t.ford_shallow,
            "caution": t.ford_caution,
            "drown": t.ford_drown,
            "max_depth_hu": round1(t.max_water_depth_hu),
        }
    })
}

fn compact_tactics_json(t: &TacticsQuerySummary) -> Value {
    json!({
        "buildable_cells": t.buildable_cells,
        "total_build_cells": t.total_build_cells,
        "roof_exploits": t.roof_exploits,
        "rush_be_to_nf_s": round1_opt(t.rush_be_to_nf_s),
        "rush_nf_to_be_s": round1_opt(t.rush_nf_to_be_s),
        "arty_can_shell_base": t.arty_can_shell_base,
        "direct_sightlines": t.direct_sightlines,
        "bases_see_each_other": t.bases_see_each_other,
        "vehicle_reachable_pct": round1(t.vehicle_reachable_pct),
        "infantry_reachable_pct": round1(t.infantry_reachable_pct),
        "isolated_pockets": t.isolated_pockets,
        "symmetry": {
            "symmetric": t.symmetric,
            "unmatched_blocks": t.unmatched_blocks,
            "unmatched_entities": t.unmatched_entities,
        }
    })
}

fn compact_economy_json(e: &EconomyQuerySummary) -> Value {
    json!({
        "be_res_s": round1(e.be_res_s),
        "nf_res_s": round1(e.nf_res_s),
        "be_refineries": e.be_refineries,
        "nf_refineries": e.nf_refineries,
        "total_nodes": e.total_nodes,
        "contested_nodes": e.contested_nodes,
        "asymmetry_pct": round1(e.asymmetry_pct),
        "balanced": e.balanced,
        "be_vf_s": round1_opt(e.be_vf_s),
        "nf_vf_s": round1_opt(e.nf_vf_s),
        "be_heavy_s": round1_opt(e.be_heavy_s),
        "nf_heavy_s": round1_opt(e.nf_heavy_s),
    })
}

fn compact_rescue_json(r: &RescueQuerySummary) -> Value {
    json!({
        "total_findings": r.total_findings,
        "power4_count": r.power4_count,
        "banned_props": r.banned_props,
        "rockcliff_skin0": r.rockcliff_skin0,
        "micro_brushes": r.micro_brushes,
        "degenerate_faces": r.degenerate_faces,
        "needs_farz_fix": r.needs_farz_fix,
        "needs_sky_camera_sync": r.needs_sky_camera_sync,
        "stuck_spawns": r.stuck_spawns,
    })
}

fn compact_opt_json(o: &MapOptimizationAudit) -> Value {
    json!({
        "hill_state": o.hill_state,
        "plane_z": round1_opt(o.current_plane_z),
        "optimal_plane_z": round1_opt(o.optimal_plane_z),
        "hidden_valley_pct": round1(o.hidden_valley_pairs_pct),
        "cores": [o.auto_core_count, o.manual_core_count],
        "poking_cores": o.poking_core_ids.len(),
        "choke_hints": [o.choke_hint_count, o.suggested_choke_hints],
        "visclusters": o.viscluster_count,
        "oversized_viscluster": o.oversized_single_viscluster,
        "unseen_faces": o.unseen_face_count,
        "tightenable_fades": o.tightenable_prop_fades,
        "solid_diet_props": o.solid_diet_props,
        "occluders": [o.occluder_count, o.bad_occluder_edge_ids.len()],
        "rare_mats_props": [o.rare_material_count, o.rare_prop_model_count],
        "trimmable_water": o.trimmable_water_ids.len(),
        "buried_water_pct": round1(o.buried_water_pct),
        "water_heights": o.distinct_water_heights,
        "reducible_p3_tiles": o.reducible_power3_tiles,
        "tris_saved_est": o.triangles_saved_est,
        "lightmap_mb": round1(o.lightmap_budget.estimated_pass_mb),
    })
}

/// Hard cap trimming `selection`, `broken_sample`, `auto_fixed`, or trailing `items` so responses stay `<= max_chars`.
pub(crate) fn enforce_json_cap(val: &mut Value, max_chars: usize) {
    while json_len(val) > max_chars {
        let mut shrank = false;
        let mut popped_item = false;
        if let Some(sel) = val.get_mut("selection").and_then(Value::as_array_mut)
            && !sel.is_empty()
        {
            sel.pop();
            shrank = true;
        } else if let Some(arr) = val.get_mut("broken_sample").and_then(Value::as_array_mut)
            && !arr.is_empty()
        {
            arr.pop();
            shrank = true;
        } else if let Some(arr) = val.get_mut("auto_fixed").and_then(Value::as_array_mut)
            && !arr.is_empty()
        {
            arr.pop();
            shrank = true;
        } else if let Some(arr) = val.get_mut("items").and_then(Value::as_array_mut)
            && !arr.is_empty()
        {
            arr.pop();
            popped_item = true;
            shrank = true;
        }
        if popped_item && let Some(obj) = val.as_object_mut() {
            let next_more = obj
                .get("more")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .saturating_add(1);
            obj.insert("more".to_owned(), json!(next_more));
            obj.insert(
                "note".to_owned(),
                json!(format!("... and {next_more} more")),
            );
        }
        if !shrank {
            break;
        }
    }
}
