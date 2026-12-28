//! Source water brush nodraw/cubemap guardians and Empires tank road-grade checks (`Paket 5.3`).

use std::collections::BTreeSet;
use std::f64::consts::PI;

use glam::{DVec2, DVec3};
use omni_map::{MAX_TANK_ROAD_GRADE_DEG, Map, is_water_material};

use crate::empires::prop_ci;
use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";
const WATER_TOP_MIN_NZ: f64 = 0.9;
const ROAD_GRADE_TOL_DEG: f64 = 0.5;

/// Run Source water nodraw-side, water cubemap-binding, and Empires road-grade checks on `map`.
pub fn check_water_and_roads(map: &Map, findings: &mut Vec<CheckFinding>) {
    check_water_brushes(map, findings);
    check_road_overlay_grades(map, findings);
}

fn check_water_brushes(map: &Map, findings: &mut Vec<CheckFinding>) {
    let bound_sides = collect_cubemap_sides(map);
    let mut non_nodraw_ids = Vec::new();
    let mut unbound_ids = Vec::new();

    for blk in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
    {
        if !blk.faces.iter().any(|f| is_water_material(&f.material)) {
            continue;
        }
        let has_non_nodraw_side = blk.faces.iter().any(|f| {
            f.plane.normal.normalize_or_zero().z <= WATER_TOP_MIN_NZ
                && !f.material.trim().eq_ignore_ascii_case(TOOL_NODRAW)
        });
        if has_non_nodraw_side {
            non_nodraw_ids.push(blk.id.clone());
        }
        let has_unbound_top = blk.faces.iter().any(|f| {
            is_water_material(&f.material)
                && f.plane.normal.normalize_or_zero().z > WATER_TOP_MIN_NZ
                && !f.vmf_side_id.is_some_and(|sid| bound_sides.contains(&sid))
        });
        if has_unbound_top {
            unbound_ids.push(blk.id.clone());
        }
    }

    if !non_nodraw_ids.is_empty() {
        findings.push(CheckFinding {
            code: "water_non_top_faces_not_nodraw".to_owned(),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Error,
            message_en: format!(
                "{} water brush(es) have non-top faces without TOOLS/TOOLSNODRAW — Source Engine VBSP requires nodraw on all 5 side and bottom faces of water brushes.",
                non_nodraw_ids.len()
            ),
            message_de: format!(
                "{} Wasser-Block/Blöcke haben Seiten- oder Bodenflächen ohne TOOLS/TOOLSNODRAW — Source Engine VBSP verlangt Nodraw auf allen 5 nicht-oberen Flächen von Wasser-Blöcken.",
                non_nodraw_ids.len()
            ),
            fix: Some(SuggestedFix::NodrawWaterSides {
                block_ids: non_nodraw_ids.clone(),
            }),
            target_ids: non_nodraw_ids,
        });
    }

    if !unbound_ids.is_empty() {
        findings.push(CheckFinding {
            code: "water_missing_cubemap_binding".to_owned(),
            category: CheckCategory::AtmosphereFog,
            severity: Severity::Warning,
            message_en: format!(
                "{} water brush(es) lack an env_cubemap `sides` binding on their top face — Source Engine renders purple/pink checkerboards on unbound water surfaces.",
                unbound_ids.len()
            ),
            message_de: format!(
                "{} Wasser-Block/Blöcke haben keine env_cubemap-`sides`-Bindung auf ihrer Oberfläche — Source Engine rendert ungebundene Wasserflächen als lila/pinkes Schachbrettmuster.",
                unbound_ids.len()
            ),
            target_ids: unbound_ids,
            fix: Some(SuggestedFix::BindWaterCubemaps),
        });
    }
}

fn collect_cubemap_sides(map: &Map) -> BTreeSet<u64> {
    let mut sides = BTreeSet::new();
    for ent in &map.entities {
        if !ent.classname.trim().eq_ignore_ascii_case("env_cubemap") {
            continue;
        }
        for (k, raw) in &ent.properties {
            if !k.eq_ignore_ascii_case("sides") {
                continue;
            }
            for tok in raw.split_whitespace() {
                if let Ok(sid) = tok.parse::<u64>() {
                    sides.insert(sid);
                }
            }
        }
    }
    sides
}

fn check_road_overlay_grades(map: &Map, findings: &mut Vec<CheckFinding>) {
    let limit_deg = MAX_TANK_ROAD_GRADE_DEG + ROAD_GRADE_TOL_DEG;
    let mut steep_ids = Vec::new();
    let mut max_slope_deg = 0.0_f64;

    for ent in &map.entities {
        if !ent.classname.trim().eq_ignore_ascii_case("info_overlay") {
            continue;
        }
        let Some(mat) = prop_ci(ent, "material") else {
            continue;
        };
        if !is_road_overlay_material(mat) {
            continue;
        }
        let Some(raw_n) = prop_ci(ent, "BasisNormal") else {
            continue;
        };
        let Some(n) = parse_vec3(raw_n) else {
            continue;
        };
        if n.length_squared() <= 1e-12 {
            continue;
        }
        let horiz = DVec2::new(n.x, n.y).length();
        let slope_deg = DVec2::new(n.z.abs(), horiz).to_angle() * (180.0 / PI);
        if slope_deg > limit_deg {
            steep_ids.push(ent.id.clone());
            max_slope_deg = max_slope_deg.max(slope_deg);
        }
    }

    if !steep_ids.is_empty() {
        findings.push(CheckFinding {
            code: "road_grade_exceeds_tank_limit".to_owned(),
            category: CheckCategory::VehicleClearance,
            severity: Severity::Warning,
            message_en: format!(
                "{} road overlay(s) exceed the {:.1}° tank road-grade limit (max {:.1}°, risking Empires Heavy Tank stall at 33°).",
                steep_ids.len(),
                limit_deg,
                max_slope_deg
            ),
            message_de: format!(
                "{} Straßen-Overlay(s) überschreiten die maximale Panzer-Steigung von {:.1}° (max. {:.1}°, Gefahr des Steckenbleibens schwerer Panzer ab 33°).",
                steep_ids.len(),
                limit_deg,
                max_slope_deg
            ),
            target_ids: steep_ids,
            fix: None,
        });
    }
}

fn is_road_overlay_material(material: &str) -> bool {
    let low = material.trim().to_ascii_lowercase();
    (low.contains("road") || low.contains("track"))
        && !low.contains("cliff")
        && !low.contains("shore")
}

fn parse_vec3(raw: &str) -> Option<DVec3> {
    let mut parts = raw.split_whitespace();
    let x = parts.next()?.parse::<f64>().ok()?;
    let y = parts.next()?.parse::<f64>().ok()?;
    let z = parts.next()?.parse::<f64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    let v = DVec3::new(x, y, z);
    v.is_finite().then_some(v)
}
