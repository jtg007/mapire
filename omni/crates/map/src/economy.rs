//! Authentic Empires 2.39 live resource economy and tech-timing calculator (`Paket 6.2`).
//!
//! Building and research costs match `scripts/buildings.txt` and `scripts/research_items.txt`.

use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};

use crate::empires_build_geom::get_prop_ci;
use crate::model::Map;

const DEFAULT_START_RES: f64 = 100.0;
const DEFAULT_START_REINF: f64 = 100.0;
const DEFAULT_RES_PER_SEC: f64 = 1.0;
const REFINERY_PAIR_RADIUS_HU: f64 = 320.0;
const CONTESTED_RATIO: f64 = 0.20;

const COST_BARRACKS: f64 = 300.0;
const COST_RADAR: f64 = 400.0;
const COST_VF: f64 = 500.0;

// (duration_s, drain_res_per_sec)
const RES_MECH: (f64, f64) = (60.0, 4.0);
const RES_UPGRADED: (f64, f64) = (300.0, 3.0);
const RES_MED: (f64, f64) = (120.0, 5.0);
const RES_ARTY: (f64, f64) = (180.0, 5.0);
const RES_ADV: (f64, f64) = (300.0, 4.0);
const RES_HEAVY: (f64, f64) = (300.0, 6.0);

/// Per-team resource economy metrics and milestone timings in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeamEconomySummary {
    pub start_res: f64,
    pub start_reinf: f64,
    pub built_refineries: usize,
    pub opening_res_per_sec: f64,
    pub natural_nodes: usize,
    pub natural_res_per_sec: f64,
    pub total_accessible_res_per_sec: f64,
    pub barracks_s: Option<f64>,
    pub radar_s: Option<f64>,
    pub vf_s: Option<f64>,
    pub med_tank_s: Option<f64>,
    pub arty_tank_s: Option<f64>,
    pub heavy_tank_s: Option<f64>,
}

/// Symmetry-oriented resource economy report comparing Brenodi Empire and Northern Faction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EconomyReport {
    pub be: TeamEconomySummary,
    pub nf: TeamEconomySummary,
    pub contested_nodes: usize,
    pub contested_res_per_sec: f64,
    pub total_nodes: usize,
    pub res_delta_per_sec: f64,
    pub res_asymmetry_pct: f64,
    pub node_count_delta: i32,
    pub balanced: bool,
}

/// Analyzes Empires 2.39 starting resources, node ownership, opening refineries, and tech timings.
pub fn analyze_map_economy(map: &Map) -> EconomyReport {
    let (mut imp_res, mut nf_res) = (DEFAULT_START_RES, DEFAULT_START_RES);
    let (mut imp_reinf, mut nf_reinf) = (DEFAULT_START_REINF, DEFAULT_START_REINF);
    let mut nodes: Vec<(DVec2, f64)> = Vec::new();
    let mut be_refs: Vec<DVec2> = Vec::new();
    let mut nf_refs: Vec<DVec2> = Vec::new();

    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        match cls.as_str() {
            "emp_info_params" => {
                imp_res = parse_f64_prop(&ent.properties, "ImpRes", DEFAULT_START_RES).max(0.0);
                nf_res = parse_f64_prop(&ent.properties, "NFRes", DEFAULT_START_RES).max(0.0);
                imp_reinf =
                    parse_f64_prop(&ent.properties, "ImpReinf", DEFAULT_START_REINF).max(0.0);
                nf_reinf = parse_f64_prop(&ent.properties, "NFReinf", DEFAULT_START_REINF).max(0.0);
            }
            "emp_resource_point" => {
                if get_prop_ci(&ent.properties, "Enabled").is_none_or(|v| v.trim() != "0")
                    && let Some(o) = ent.origin()
                {
                    let rate =
                        parse_f64_prop(&ent.properties, "ResourcesSecond", DEFAULT_RES_PER_SEC)
                            .max(0.0);
                    nodes.push((o.truncate(), rate));
                }
            }
            "emp_building_imp_refinery" => {
                if get_prop_ci(&ent.properties, "startBuilt").is_some_and(|v| v.trim() == "1")
                    && let Some(o) = ent.origin()
                {
                    be_refs.push(o.truncate());
                }
            }
            "emp_building_nf_refinery" => {
                if get_prop_ci(&ent.properties, "startBuilt").is_some_and(|v| v.trim() == "1")
                    && let Some(o) = ent.origin()
                {
                    nf_refs.push(o.truncate());
                }
            }
            _ => {}
        }
    }

    let be_base = find_team_base_origin(map, true).map(|p| p.truncate());
    let nf_base = find_team_base_origin(map, false).map(|p| p.truncate());

    let (mut be_nat_nodes, mut nf_nat_nodes, mut contested_nodes) = (0usize, 0usize, 0usize);
    let (mut be_nat_res, mut nf_nat_res, mut contested_res) = (0.0f64, 0.0f64, 0.0f64);
    for &(xy, rate) in &nodes {
        match (be_base, nf_base) {
            (Some(be), Some(nf)) => {
                let d_be = xy.distance(be);
                let d_nf = xy.distance(nf);
                let d_max = d_be.max(d_nf);
                if d_max <= 1e-6 || (d_be - d_nf).abs() <= CONTESTED_RATIO * d_max {
                    contested_nodes += 1;
                    contested_res += rate;
                } else if d_be < d_nf {
                    be_nat_nodes += 1;
                    be_nat_res += rate;
                } else {
                    nf_nat_nodes += 1;
                    nf_nat_res += rate;
                }
            }
            _ => {
                contested_nodes += 1;
                contested_res += rate;
            }
        }
    }

    let be_open_res = pair_refinery_income(&be_refs, &nodes);
    let nf_open_res = pair_refinery_income(&nf_refs, &nodes);

    let be = build_team_summary(
        imp_res,
        imp_reinf,
        be_refs.len(),
        be_open_res,
        be_nat_nodes,
        be_nat_res,
        be_nat_res + contested_res * 0.5,
    );
    let nf = build_team_summary(
        nf_res,
        nf_reinf,
        nf_refs.len(),
        nf_open_res,
        nf_nat_nodes,
        nf_nat_res,
        nf_nat_res + contested_res * 0.5,
    );

    let res_delta_per_sec = be.natural_res_per_sec - nf.natural_res_per_sec;
    let max_nat = be.natural_res_per_sec.max(nf.natural_res_per_sec);
    let res_asymmetry_pct = if max_nat > 1e-9 {
        (res_delta_per_sec.abs() / max_nat) * 100.0
    } else {
        0.0
    };
    let node_count_delta = be.natural_nodes as i32 - nf.natural_nodes as i32;
    let balanced = res_asymmetry_pct <= 10.0 && node_count_delta.abs() <= 1;

    EconomyReport {
        be,
        nf,
        contested_nodes,
        contested_res_per_sec: contested_res,
        total_nodes: nodes.len(),
        res_delta_per_sec,
        res_asymmetry_pct,
        node_count_delta,
        balanced,
    }
}

pub(crate) fn find_team_base_origin(map: &Map, is_be: bool) -> Option<DVec3> {
    let (cmd_cls, spawn_cls) = if is_be {
        ("emp_imp_commander", "emp_info_player_imp")
    } else {
        ("emp_nf_commander", "emp_info_player_nf")
    };
    let mut spawn_sum = DVec3::ZERO;
    let mut spawn_cnt = 0usize;
    for ent in &map.entities {
        let cls = ent.classname.trim();
        if cls.eq_ignore_ascii_case(cmd_cls)
            && let Some(o) = ent.origin()
        {
            return Some(o);
        }
        if cls.eq_ignore_ascii_case(spawn_cls)
            && let Some(o) = ent.origin()
        {
            spawn_sum += o;
            spawn_cnt += 1;
        }
    }
    (spawn_cnt > 0).then(|| spawn_sum / (spawn_cnt as f64))
}

fn pair_refinery_income(refineries: &[DVec2], nodes: &[(DVec2, f64)]) -> f64 {
    let mut used = vec![false; nodes.len()];
    let mut total = 0.0;
    for &rxy in refineries {
        let best = nodes
            .iter()
            .enumerate()
            .filter(|&(idx, _)| !used[idx])
            .map(|(idx, &(nxy, rate))| (idx, rxy.distance(nxy), rate))
            .filter(|&(_, dist, _)| dist <= REFINERY_PAIR_RADIUS_HU + 1e-6)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((idx, _, rate)) = best {
            used[idx] = true;
            total += rate;
        }
    }
    total
}

fn build_team_summary(
    start_res: f64,
    start_reinf: f64,
    built_refineries: usize,
    opening_res_per_sec: f64,
    natural_nodes: usize,
    natural_res_per_sec: f64,
    total_accessible_res_per_sec: f64,
) -> TeamEconomySummary {
    let rate = total_accessible_res_per_sec;
    let barracks_s = time_for_cost(start_res, rate, COST_BARRACKS);
    let radar_s = time_for_cost(start_res, rate, COST_RADAR);
    let vf_s = time_for_cost(start_res, rate, COST_VF);
    let med_tank_s = radar_s.and_then(|rt| {
        research_chain_time(rt, start_res, rate, &[RES_MECH, RES_UPGRADED, RES_MED])
    });
    let arty_tank_s = radar_s.and_then(|rt| {
        research_chain_time(rt, start_res, rate, &[RES_MECH, RES_UPGRADED, RES_ARTY])
    });
    let heavy_tank_s = radar_s.and_then(|rt| {
        research_chain_time(
            rt,
            start_res,
            rate,
            &[RES_MECH, RES_UPGRADED, RES_ADV, RES_HEAVY],
        )
    });
    TeamEconomySummary {
        start_res,
        start_reinf,
        built_refineries,
        opening_res_per_sec,
        natural_nodes,
        natural_res_per_sec,
        total_accessible_res_per_sec,
        barracks_s,
        radar_s,
        vf_s,
        med_tank_s,
        arty_tank_s,
        heavy_tank_s,
    }
}

fn time_for_cost(start_res: f64, rate: f64, cost: f64) -> Option<f64> {
    if cost <= start_res {
        Some(0.0)
    } else if rate <= 1e-9 {
        None
    } else {
        Some((cost - start_res) / rate)
    }
}

fn research_chain_time(
    radar_t: f64,
    start_res: f64,
    rate: f64,
    steps: &[(f64, f64)],
) -> Option<f64> {
    let mut t = radar_t;
    let mut res = (start_res + rate * radar_t - COST_RADAR).max(0.0);
    for &(dur_s, drain_per_s) in steps {
        let cost = dur_s * drain_per_s;
        let step_t = if res >= cost {
            dur_s
        } else if rate <= 1e-9 {
            return None;
        } else {
            dur_s.max((cost - res) / rate)
        };
        t += step_t;
        res = (res + rate * step_t - cost).max(0.0);
    }
    Some(t)
}

fn parse_f64_prop(
    props: &std::collections::BTreeMap<String, String>,
    key: &str,
    default: f64,
) -> f64 {
    get_prop_ci(props, key)
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}
