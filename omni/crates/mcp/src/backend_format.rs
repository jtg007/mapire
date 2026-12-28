use omni_session::{
    AutoFixSummary, CheckFinding, CheckReport, CompileDeltaKind, IoAuditReport, IoSimResult,
    PlaySummary,
};
use serde_json::{Value, json};

pub(crate) const MAX_CHECK_JSON_CHARS: usize = 1_680;
const MAX_MESSAGE_CHARS: usize = 220;
const MAX_SIM_TRACE: usize = 10;
const MAX_SIM_STATES: usize = 8;

pub(crate) fn compact_check_json(
    report: &CheckReport,
    io_audit: &IoAuditReport,
    compile_delta: CompileDeltaKind,
    simulation: Option<&IoSimResult>,
    applied_fix: Option<&AutoFixSummary>,
    selection: &[String],
) -> (Value, usize) {
    const MAX_FINDINGS: usize = 6;
    let total_findings = report.findings.len();
    // One entry per kind of finding: the rest of a kind only adds its targets.
    let mut groups: Vec<Vec<&CheckFinding>> = Vec::new();
    for finding in &report.findings {
        match groups
            .iter_mut()
            .find(|g| g[0].code == finding.code && g[0].severity == finding.severity)
        {
            Some(group) => group.push(finding),
            None => groups.push(vec![finding]),
        }
    }
    let more: usize = groups.iter().skip(MAX_FINDINGS).map(Vec::len).sum();
    let compact_findings: Vec<Value> = groups
        .iter()
        .take(MAX_FINDINGS)
        .map(|group| {
            let first = group[0];
            let targets: Vec<&String> = group
                .iter()
                .flat_map(|f| f.target_ids.iter().take(4))
                .take(6)
                .collect();
            let mut entry = json!({
                "code": first.code,
                "severity": first.severity,
                "message": truncate_str(&first.message_en, MAX_MESSAGE_CHARS),
                "targets": targets,
                "fixable": group.iter().any(|f| f.fix.is_some()),
            });
            if group.len() > 1
                && let Some(obj) = entry.as_object_mut()
            {
                obj.insert("count".to_owned(), json!(group.len()));
            }
            entry
        })
        .collect();

    let mut val = json!({
        "overall": report.overall,
        "target_players": report.target_players,
        "structural_grid_hu": report.structural_grid_hu,
        "used_edicts": report.headroom.used_edicts,
        "max_static_edicts": report.headroom.max_static_edicts,
        "free_edicts": report.headroom.free_edicts,
        "est_vehicles": report.headroom.estimated_buildable_vehicles,
        "brushes": report.brush_count,
        "io_edges": io_audit.edge_count,
        "io_broken": io_audit.broken_targets.len(),
        "io_cycles": io_audit.zero_delay_cycles.len(),
        "compile_delta": compile_delta,
        "findings": compact_findings,
        "selection": selection,
    });
    if let Some(obj) = val.as_object_mut() {
        if let Some(sim) = simulation {
            obj.insert("simulation".to_owned(), compact_simulation_json(sim));
        }
        if more > 0 {
            obj.insert("more".to_owned(), json!(more));
            obj.insert("note".to_owned(), json!(format!("... and {more} more")));
        }
        if let Some(fx) = applied_fix {
            obj.insert("auto_fixed".to_owned(), json!(fx.applied_codes));
            obj.insert("fix_commands".to_owned(), json!(fx.commands_run));
        }
    }
    if let Some(sim) = simulation {
        enforce_check_budget(&mut val, sim, total_findings);
    }
    (val, total_findings)
}

pub(crate) fn compact_play_json(s: &PlaySummary, selection: &[String]) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("success".to_owned(), json!(s.success));
    obj.insert("leaked".to_owned(), json!(s.leaked));
    obj.insert("launched".to_owned(), json!(s.launched));
    obj.insert("profile".to_owned(), json!(s.profile));
    if s.cancelled {
        obj.insert("cancelled".to_owned(), json!(true));
    }
    if s.hotpatched {
        obj.insert("hotpatched".to_owned(), json!(true));
        obj.insert("hotpatch_ms".to_owned(), json!(s.hotpatch_ms));
        obj.insert("entities_patched".to_owned(), json!(s.entities_patched));
    }
    if s.prt_path.is_some() {
        obj.insert("has_portals".to_owned(), json!(true));
    }
    if let Some(tc) = &s.toolchain {
        obj.insert("toolchain".to_owned(), json!(tc));
    }
    if s.deployed_bsp_path.is_some() {
        obj.insert("bsp_deployed".to_owned(), json!(true));
    }
    if !s.packed_assets.is_empty() || s.pakfile_bytes > 0 {
        obj.insert("packed_count".to_owned(), json!(s.packed_assets.len()));
        obj.insert(
            "packed_sample".to_owned(),
            json!(s.packed_assets.iter().take(6).collect::<Vec<_>>()),
        );
        obj.insert("pakfile_bytes".to_owned(), json!(s.pakfile_bytes));
    }
    if !s.missing_assets.is_empty() {
        obj.insert(
            "missing_assets".to_owned(),
            json!(s.missing_assets.iter().take(6).collect::<Vec<_>>()),
        );
    }
    if let Some(t) = &s.telemetry {
        obj.insert("headline".to_owned(), json!(t.headline));
        if let Some(pct) = t.vvis.avg_pvs_visible_pct {
            obj.insert("vvis_pvs_pct".to_owned(), json!(pct));
        }
        if let Some(ed) = &t.edicts {
            obj.insert("used_edicts".to_owned(), json!(ed.used_edicts));
            obj.insert("free_edicts".to_owned(), json!(ed.free_edicts));
        }
        if let Some(b) = &t.bsp_budget {
            if b.lightmap_ldr_bytes + b.lightmap_hdr_bytes > 0 {
                obj.insert(
                    "lightmap_mb".to_owned(),
                    json!((b.lightmap_total_mb() * 10.0).round() / 10.0),
                );
                obj.insert(
                    "lightmap_pages".to_owned(),
                    json!(b.estimated_lightmap_pages()),
                );
            }
            let over: Vec<&str> = b
                .over_limit()
                .into_iter()
                .map(|u| u.name.as_str())
                .collect();
            if !over.is_empty() {
                obj.insert("bsp_over_limit".to_owned(), json!(over));
            }
        }
    }
    if !s.leak_points.is_empty() {
        const MAX_LEAK_PTS: usize = 8;
        let sampled = sample_leak_points(&s.leak_points, MAX_LEAK_PTS);
        obj.insert("leak_points".to_owned(), json!(sampled));
        if s.leak_points.len() > MAX_LEAK_PTS {
            obj.insert("leak_point_count".to_owned(), json!(s.leak_points.len()));
        }
    }
    if let Some(de) = &s.leak_de {
        obj.insert("leak_de".to_owned(), json!(truncate_str(de, 180)));
    }
    if let Some(en) = &s.leak_en {
        obj.insert("leak_en".to_owned(), json!(truncate_str(en, 180)));
    }
    if !s.diagnostics.is_empty() {
        let diags: Vec<String> = s
            .diagnostics
            .iter()
            .take(6)
            .map(|d| truncate_str(d, 110))
            .collect();
        obj.insert("diagnostics".to_owned(), json!(diags));
    }
    obj.insert("selection".to_owned(), json!(selection));
    Value::Object(obj)
}

pub(crate) fn compact_simulation_json(sim: &IoSimResult) -> Value {
    let trace_total = sim.trace.len();
    let trace_sliced = trace_total > MAX_SIM_TRACE;
    let trace: Vec<String> = sim
        .trace
        .iter()
        .take(MAX_SIM_TRACE)
        .map(|ev| {
            let line = if ev.parameter.is_empty() {
                format!(
                    "{:.2}s {}.{} -> {}:{}",
                    ev.time_s, ev.source_name, ev.output, ev.target_name, ev.input
                )
            } else {
                format!(
                    "{:.2}s {}.{} -> {}:{}({})",
                    ev.time_s, ev.source_name, ev.output, ev.target_name, ev.input, ev.parameter
                )
            };
            truncate_str(&line, 88)
        })
        .collect();

    let mut active_states = Vec::new();
    let mut idle_states = Vec::new();
    for st in sim.final_states.values() {
        let is_active =
            st.received_inputs > 0 || st.fired_outputs > 0 || st.killed || !st.state.is_empty();
        if is_active {
            active_states.push(st);
        } else {
            idle_states.push(st);
        }
    }
    let states_total = active_states.len() + idle_states.len();
    let states_sliced = states_total > MAX_SIM_STATES;
    let states: Vec<String> = active_states
        .into_iter()
        .chain(idle_states)
        .take(MAX_SIM_STATES)
        .map(|st| {
            let label = if st.targetname.is_empty() {
                st.entity_id.as_str()
            } else {
                st.targetname.as_str()
            };
            let mut parts = Vec::with_capacity(4);
            if st.received_inputs > 0 || st.fired_outputs > 0 {
                parts.push(format!(
                    "in={} out={}",
                    st.received_inputs, st.fired_outputs
                ));
            }
            if st.disabled {
                parts.push("disabled".to_owned());
            }
            if st.killed {
                parts.push("killed".to_owned());
            }
            for (k, v) in st.state.iter().take(2) {
                parts.push(format!("{k}={}", truncate_str(&v.to_string(), 16)));
            }
            if parts.is_empty() {
                parts.push("idle".to_owned());
            }
            truncate_str(
                &format!("{label}({}): {}", st.classname, parts.join(" ")),
                84,
            )
        })
        .collect();

    let mut obj = serde_json::Map::new();
    obj.insert("events_processed".to_owned(), json!(sim.events_fired));
    obj.insert(
        "truncated".to_owned(),
        json!(sim.halted_by_limit || trace_sliced || states_sliced),
    );
    if trace_sliced {
        obj.insert("trace_total".to_owned(), json!(trace_total));
    }
    if states_sliced {
        obj.insert("states_total".to_owned(), json!(states_total));
    }
    let warnings: Vec<String> = sim
        .warnings
        .iter()
        .take(4)
        .map(|w| truncate_str(w, 80))
        .collect();
    obj.insert("warnings".to_owned(), json!(warnings));
    obj.insert("trace".to_owned(), json!(trace));
    obj.insert("states".to_owned(), json!(states));
    Value::Object(obj)
}

pub(crate) fn enforce_check_budget(val: &mut Value, sim: &IoSimResult, total_findings: usize) {
    let serialized_len = |v: &Value| serde_json::to_string(v).map_or(usize::MAX, |s| s.len());
    if serialized_len(val) <= MAX_CHECK_JSON_CHARS {
        return;
    }

    let trace_total = sim.trace.len();
    let states_total = sim.final_states.len();
    let mut trimmed_sim = false;

    while serialized_len(val) > MAX_CHECK_JSON_CHARS {
        let mut shrank = false;
        if let Some(sim_obj) = val.get_mut("simulation").and_then(Value::as_object_mut) {
            if let Some(states) = sim_obj.get_mut("states").and_then(Value::as_array_mut)
                && !states.is_empty()
            {
                states.pop();
                sim_obj.insert("states_total".to_owned(), json!(states_total));
                trimmed_sim = true;
                shrank = true;
            } else if let Some(trace) = sim_obj.get_mut("trace").and_then(Value::as_array_mut)
                && !trace.is_empty()
            {
                trace.pop();
                sim_obj.insert("trace_total".to_owned(), json!(trace_total));
                trimmed_sim = true;
                shrank = true;
            } else if let Some(warns) = sim_obj.get_mut("warnings").and_then(Value::as_array_mut)
                && !warns.is_empty()
            {
                warns.pop();
                trimmed_sim = true;
                shrank = true;
            }
            if trimmed_sim {
                sim_obj.insert("truncated".to_owned(), json!(true));
            }
        }
        if !shrank {
            let kept = if let Some(arr) = val.get_mut("findings").and_then(Value::as_array_mut)
                && !arr.is_empty()
            {
                arr.pop();
                let kept = arr
                    .iter()
                    .map(|entry| entry["count"].as_u64().unwrap_or(1) as usize)
                    .sum();
                Some(kept)
            } else {
                None
            };
            if let Some(kept_len) = kept
                && let Some(obj) = val.as_object_mut()
            {
                let more = total_findings.saturating_sub(kept_len);
                obj.insert("more".to_owned(), json!(more));
                obj.insert("note".to_owned(), json!(format!("... and {more} more")));
                continue;
            }
            break;
        }
    }
}

fn sample_leak_points(pts: &[[f64; 3]], max_pts: usize) -> Vec<[f64; 3]> {
    if pts.len() <= max_pts || max_pts < 2 {
        return pts.to_vec();
    }
    let last = pts.len() - 1;
    (0..max_pts)
        .map(|i| {
            let idx = (i * last) / (max_pts - 1);
            pts[idx]
        })
        .collect()
}

pub(crate) fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() > max_chars {
        format!(
            "{}...",
            s.chars()
                .take(max_chars.saturating_sub(3))
                .collect::<String>()
        )
    } else {
        s.to_owned()
    }
}

/// Adds a list to an answer, but only when there is something in it.
pub(crate) fn add_list(answer: &mut Value, key: &str, items: &[String]) {
    if !items.is_empty()
        && let Some(obj) = answer.as_object_mut()
    {
        obj.insert(key.to_owned(), json!(items));
    }
}
