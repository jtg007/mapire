//! Pure helper routines for `PlaytestSession`: wheel suspension rays, door state sync, and I/O logs.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec2;
use omni_logic::{EntitySimState, IoSimResult, IoTraceEvent};
use omni_map::{
    CollisionMask, EmpiresVehicleSpec, InteractableHit, Map, PlaytestState, PlaytestWorld,
    probe_vehicle_ground,
};

pub(crate) fn compute_wheel_rays(
    world: &PlaytestWorld,
    state: &PlaytestState,
    sp: &EmpiresVehicleSpec,
) -> Vec<([f64; 3], [f64; 3], u8)> {
    let cs = DVec2::from_angle(state.yaw_deg.to_radians());
    let (fx, fy, rx, ry) = (cs.y, cs.x, cs.x, -cs.y);
    let (hl, hw) = (sp.half_length_hu, sp.half_width_hu);
    let p = probe_vehicle_ground(world, state.x, state.y, state.yaw_deg, sp, state.z);
    // Corners first (FL, FR, RL, RR), then mid axle (ML, MR) when `axle_count >= 3`.
    let layout = [
        (hl, -hw, 1.0, 1.0),
        (hl, hw, 1.0, -1.0),
        (-hl, -hw, -1.0, 1.0),
        (-hl, hw, -1.0, -1.0),
        (0.0, -hw, 0.0, 1.0),
        (0.0, hw, 0.0, -1.0),
    ];
    let n = if sp.axle_count >= 3 { 6 } else { 4 };
    let pts: Vec<_> = layout[..n]
        .iter()
        .map(|&(s, t, sf, tf)| {
            let (wx, wy) = (state.x + fx * s + rx * t, state.y + fy * s + ry * t);
            let g = world.sample_ground(wx, wy, state.z, CollisionMask::Vehicle);
            let gz = if g.found { g.z_hu } else { state.z };
            (wx, wy, g.found, gz, sf, tf)
        })
        .collect();
    let (zl, zr) = if n == 6 {
        (
            (pts[0].3 + pts[2].3 + pts[4].3) / 3.0,
            (pts[1].3 + pts[3].3 + pts[5].3) / 3.0,
        )
    } else {
        (0.5 * (pts[0].3 + pts[2].3), 0.5 * (pts[1].3 + pts[3].3))
    };
    let (hp, hr) = (
        0.25 * ((pts[0].3 + pts[1].3) - (pts[2].3 + pts[3].3)),
        0.5 * (zl - zr),
    );
    let susp = (sp.wheel_radius_hu * 1.15).max(24.0);
    pts.into_iter()
        .map(|(wx, wy, found, gz, sf, tf)| {
            let wp = p.z_support + hp * sf + hr * tf;
            let end_z = if found { gz } else { wp - susp };
            let code = if p.belly_clearance_hu < -4.0 {
                2
            } else if !found || (wp - end_z) > 10.0 {
                1
            } else {
                0
            };
            ([wx, wy, wp + susp], [wx, wy, end_z], code)
        })
        .collect()
}

const PENDING_DOOR_INPUTS: &[&str] = &[
    "open",
    "close",
    "toggle",
    "lock",
    "unlock",
    "kill",
    "killhierarchy",
];

pub(crate) fn collect_pending_door_events(
    map: &Map,
    res: &IoSimResult,
    base_time_s: f64,
    out: &mut Vec<(f64, IoTraceEvent)>,
) {
    let door_ids: BTreeSet<&str> = map
        .entities
        .iter()
        .filter(|e| is_door_class(&e.classname))
        .map(|e| e.id.as_str())
        .collect();
    for ev in &res.trace {
        if ev.time_s <= 1e-4
            || ev.source_id == "_stimulus"
            || ev.source_id == "_scenario"
            || !door_ids.contains(ev.target_id.as_str())
        {
            continue;
        }
        let inp = ev.input.trim().to_ascii_lowercase();
        if !PENDING_DOOR_INPUTS.contains(&inp.as_str()) {
            continue;
        }
        out.push((base_time_s + ev.time_s, ev.clone()));
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.seq.cmp(&b.1.seq)));
}

pub(crate) fn is_door_class(cls: &str) -> bool {
    cls.eq_ignore_ascii_case("func_door") || cls.eq_ignore_ascii_case("func_door_rotating")
}

pub(crate) fn initial_open_door_ids(map: &Map) -> BTreeSet<String> {
    map.entities
        .iter()
        .filter(|e| {
            is_door_class(&e.classname)
                && e.properties
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("spawnflags"))
                    .and_then(|(_, v)| v.trim().parse::<i32>().ok())
                    .is_some_and(|sf| (sf & 1) != 0)
        })
        .map(|e| e.id.clone())
        .collect()
}

pub(crate) fn open_door_ids_from_states(
    states: &BTreeMap<String, EntitySimState>,
) -> BTreeSet<String> {
    states
        .values()
        .filter(|s| {
            is_door_class(&s.classname)
                && (s.killed || s.state.get("state").and_then(|v| v.as_str()) == Some("open"))
        })
        .map(|s| s.entity_id.clone())
        .collect()
}

pub(crate) fn summarize_io_event<'a>(
    cls: &str,
    hit: &InteractableHit,
    default_out: &'a str,
    res: &IoSimResult,
    open_ids: &BTreeSet<String>,
    opened: &[String],
    closed: &[String],
) -> (&'a str, String) {
    let out = if matches!(cls, "func_door" | "func_door_rotating") {
        if res.warnings.iter().any(|w| w.contains("Locked door")) {
            "OnLockedUse"
        } else if open_ids.contains(&hit.entity_id) {
            "OnOpen"
        } else {
            "OnClose"
        }
    } else if cls == "func_button"
        && res
            .trace
            .iter()
            .any(|e| e.output.eq_ignore_ascii_case("OnUseLocked"))
    {
        "OnUseLocked"
    } else if matches!(cls, "trigger_multiple" | "trigger_once")
        && !res
            .trace
            .iter()
            .any(|e| e.output.eq_ignore_ascii_case("OnTrigger"))
        && res
            .trace
            .iter()
            .any(|e| e.output.eq_ignore_ascii_case("OnStartTouch"))
    {
        "OnStartTouch"
    } else {
        default_out
    };
    let lbl = if hit.targetname.trim().is_empty() {
        hit.entity_id.as_str()
    } else {
        hit.targetname.trim()
    };
    let mut parts = vec![format!("{lbl}.{out}")];
    let chain: Vec<_> = res
        .trace
        .iter()
        .filter(|e| e.source_id != "_stimulus" && e.source_id != "_scenario")
        .take(3)
        .map(|e| format!("{}->{}({})", e.source_name, e.target_name, e.input))
        .collect();
    if !chain.is_empty() {
        parts.push(chain.join(", "));
    }
    if !opened.is_empty() {
        parts.push(format!("opened: {}", opened.join(", ")));
    }
    if !closed.is_empty() {
        parts.push(format!("closed: {}", closed.join(", ")));
    }
    if let Some(w) = res.warnings.first() {
        parts.push(w.clone());
    }
    (out, parts.join(" | "))
}
