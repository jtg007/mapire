//! Empires vehicle/commander clearance, resource pairing, and BE-vs-NF tactical fairness checks.

use glam::DVec3;
use omni_map::{Aabb, Entity, Map};

use crate::empires::prop_ci;
use crate::model::{CheckCategory, CheckFinding, Severity};

const COMMANDER_CORE_RADIUS_HU: f64 = 128.0;
const COMMANDER_STRICT_RADIUS_HU: f64 = 192.0;
const HEAVY_TANK_WIDTH_MARGIN_HU: f64 = 240.0; // NF Heavy Tank 216 HU + 24 HU margin
const RESOURCE_PAIR_RADIUS_HU: f64 = 64.0;
const REFINERY_NODE_SNAP_RADIUS_HU: f64 = 128.0;
const MAX_FAIR_DISTANCE_ASYMMETRY: f64 = 0.15;

/// Run vehicle clearance, resource node pairing, refinery links, Empires FGD key sanity,
/// tactical symmetry, and overview camera checks.
pub fn check_vehicles_and_balance(map: &Map, findings: &mut Vec<CheckFinding>) {
    let solid_boxes = collect_solid_aabbs(map);
    check_commander_and_building_clearance(map, &solid_boxes, findings);
    check_narrow_vehicle_passages(&solid_boxes, map, findings);
    check_resource_pairing(map, &solid_boxes, findings);
    check_refinery_resource_links(map, findings);
    check_empires_fgd_keyvalues(map, findings);
    check_tactical_fairness_and_overview(map, &solid_boxes, findings);
}

struct SolidBox {
    id: String,
    aabb: Aabb,
    is_sky: bool,
}

fn is_non_solid_tool_brush(blk: &omni_map::Block) -> bool {
    const NON_SOLID: &[&str] = &[
        "toolsskybox",
        "toolshint",
        "toolsskip",
        "toolstrigger",
        "toolsareaportal",
        "toolsfog",
        "toolsoccluder",
        "toolsblocklight",
        "toolsnpcclip",
    ];
    !blk.faces.is_empty()
        && blk.faces.iter().all(|f| {
            let low = f.material.trim().to_ascii_lowercase().replace('\\', "/");
            NON_SOLID.iter().any(|t| low.contains(t))
        })
}

fn collect_solid_aabbs(map: &Map) -> Vec<SolidBox> {
    let mut out = Vec::new();
    for blk in &map.blocks {
        if omni_map::is_skybox_ring_block(blk)
            || omni_map::block_has_displacement(blk)
            || blk.name.as_deref() == Some(omni_map::TERRAIN_SEAL_NAME)
        {
            continue;
        }
        if !is_non_solid_tool_brush(blk)
            && let Ok(aabb) = blk.bounds()
        {
            let is_sky = blk
                .faces
                .iter()
                .any(|f| f.material.to_ascii_lowercase().contains("toolsskybox"));
            out.push(SolidBox {
                id: blk.id.clone(),
                aabb,
                is_sky,
            });
        }
    }
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if matches!(cls.as_str(), "func_detail" | "func_brush" | "func_wall") {
            for blk in &ent.blocks {
                if !is_non_solid_tool_brush(blk)
                    && let Ok(aabb) = blk.bounds()
                {
                    out.push(SolidBox {
                        id: ent.id.clone(),
                        aabb,
                        is_sky: false,
                    });
                }
            }
        }
    }
    out
}

fn horizontal_dist_point_to_aabb(p: DVec3, b: &Aabb) -> f64 {
    let dx = if p.x < b.min.x {
        b.min.x - p.x
    } else if p.x > b.max.x {
        p.x - b.max.x
    } else {
        0.0
    };
    let dy = if p.y < b.min.y {
        b.min.y - p.y
    } else if p.y > b.max.y {
        p.y - b.max.y
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}

fn point_inside_aabb(p: DVec3, b: &Aabb) -> bool {
    p.x > b.min.x + 0.5
        && p.x < b.max.x - 0.5
        && p.y > b.min.y + 0.5
        && p.y < b.max.y - 0.5
        && p.z > b.min.z + 0.5
        && p.z < b.max.z - 0.5
}

fn check_commander_and_building_clearance(
    map: &Map,
    solids: &[SolidBox],
    findings: &mut Vec<CheckFinding>,
) {
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        let Some(origin) = ent.origin() else {
            continue;
        };

        if cls == "emp_imp_commander" || cls == "emp_nf_commander" {
            let mut core_blocked = Vec::new();
            let mut strict_blocked = Vec::new();
            for s in solids {
                // Ignore floor below the commander (max.z <= origin.z) and ceiling well above.
                if s.aabb.max.z <= origin.z + 4.0 || s.aabb.min.z >= origin.z + 140.0 {
                    continue;
                }
                let d = horizontal_dist_point_to_aabb(origin, &s.aabb);
                if d < COMMANDER_CORE_RADIUS_HU {
                    core_blocked.push(s.id.clone());
                } else if d < COMMANDER_STRICT_RADIUS_HU {
                    strict_blocked.push(s.id.clone());
                }
            }
            if !core_blocked.is_empty() {
                findings.push(CheckFinding {
                    code: "commander_clearance_blocked".to_owned(),
                    category: CheckCategory::VehicleClearance,
                    severity: Severity::Error,
                    message_en: format!(
                        "Commander `{}` (`{cls}`) is blocked within its 128 HU Command Vehicle collision radius by {} solid(s).",
                        ent.id,
                        core_blocked.len()
                    ),
                    message_de: format!(
                        "Commander `{}` (`{cls}`) ist innerhalb seines 128-HU-Kollisionsradius durch {} Block/Blöcke blockiert.",
                        ent.id,
                        core_blocked.len()
                    ),
                    target_ids: std::iter::once(ent.id.clone()).chain(core_blocked).collect(),
                    fix: None,
                });
            } else if !strict_blocked.is_empty() {
                findings.push(CheckFinding {
                    code: "commander_clearance_tight".to_owned(),
                    category: CheckCategory::VehicleClearance,
                    severity: Severity::Warning,
                    message_en: format!(
                        "Commander `{}` (`{cls}`) has tight maneuvering room (< 192 HU clearance).",
                        ent.id
                    ),
                    message_de: format!(
                        "Commander `{}` (`{cls}`) hat wenig Rangierraum (< 192 HU Abstand).",
                        ent.id
                    ),
                    target_ids: std::iter::once(ent.id.clone())
                        .chain(strict_blocked)
                        .collect(),
                    fix: None,
                });
            }
        }
    }
}

fn check_narrow_vehicle_passages(solids: &[SolidBox], map: &Map, findings: &mut Vec<CheckFinding>) {
    let has_commanders = map.entities.iter().any(|e| {
        e.classname.eq_ignore_ascii_case("emp_imp_commander")
            || e.classname.eq_ignore_ascii_case("emp_nf_commander")
    });
    if !has_commanders {
        return;
    }

    // Collect vertical interior wall-like solids (not skybox, not floor slabs).
    let walls: Vec<&SolidBox> = solids
        .iter()
        .filter(|s| {
            let sz = s.aabb.size();
            !s.is_sky && sz.z >= 96.0 && sz.x.min(sz.y) <= 128.0
        })
        .collect();

    let mut narrow_pairs = Vec::new();
    for i in 0..walls.len() {
        for j in (i + 1)..walls.len() {
            if walls[i].id == walls[j].id {
                continue;
            }
            let a = &walls[i].aabb;
            let b = &walls[j].aabb;
            let z_overlap = a.max.z.min(b.max.z) - a.min.z.max(b.min.z);
            if z_overlap < 96.0 {
                continue;
            }
            let x_gap = (b.min.x - a.max.x).max(a.min.x - b.max.x);
            let y_gap = (b.min.y - a.max.y).max(a.min.y - b.max.y);
            let x_overlap = a.max.x.min(b.max.x) - a.min.x.max(b.min.x);
            let y_overlap = a.max.y.min(b.max.y) - a.min.y.max(b.min.y);

            let narrow_x = x_gap > 16.0 && x_gap < HEAVY_TANK_WIDTH_MARGIN_HU && y_overlap > 32.0;
            let narrow_y = y_gap > 16.0 && y_gap < HEAVY_TANK_WIDTH_MARGIN_HU && x_overlap > 32.0;
            if narrow_x || narrow_y {
                narrow_pairs.push(walls[i].id.clone());
                narrow_pairs.push(walls[j].id.clone());
                if narrow_pairs.len() >= 16 {
                    break;
                }
            }
        }
    }

    if !narrow_pairs.is_empty() {
        findings.push(CheckFinding {
            code: "narrow_vehicle_passage".to_owned(),
            category: CheckCategory::VehicleClearance,
            severity: Severity::Warning,
            message_en: format!(
                "Detected {} narrow wall gap(s) (< 240 HU) — NF/BE Heavy Tanks (216 HU wide) cannot pass through.",
                narrow_pairs.len() / 2
            ),
            message_de: format!(
                "{} enge Durchfahrt(en) (< 240 HU) erkannt — schwere Panzer (216 HU breit) passen hier nicht durch.",
                narrow_pairs.len() / 2
            ),
            target_ids: narrow_pairs,
            fix: None,
        });
    }
}

fn check_resource_pairing(map: &Map, solids: &[SolidBox], findings: &mut Vec<CheckFinding>) {
    let points: Vec<(&Entity, DVec3)> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_resource_point"))
        .filter_map(|e| e.origin().map(|o| (e, o)))
        .collect();
    let props: Vec<DVec3> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_resource_point_prop"))
        .filter_map(Entity::origin)
        .collect();

    let mut unpaired = Vec::new();
    let mut buried = Vec::new();

    for &(ent, origin) in &points {
        let has_prop = props
            .iter()
            .any(|p| p.truncate().distance(origin.truncate()) <= RESOURCE_PAIR_RADIUS_HU);
        if !has_prop {
            unpaired.push(ent.id.clone());
        }
        if solids.iter().any(|s| point_inside_aabb(origin, &s.aabb)) {
            buried.push(ent.id.clone());
        }
    }

    if !unpaired.is_empty() {
        findings.push(CheckFinding {
            code: "unpaired_resource_point".to_owned(),
            category: CheckCategory::TacticalBalance,
            severity: Severity::Warning,
            message_en: format!(
                "{} `emp_resource_point`(s) have no matching `emp_resource_point_prop` within 64 HU.",
                unpaired.len()
            ),
            message_de: format!(
                "{} `emp_resource_point`(s) haben keinen passenden `emp_resource_point_prop` innerhalb von 64 HU.",
                unpaired.len()
            ),
            target_ids: unpaired,
            fix: None,
        });
    }
    if !buried.is_empty() {
        findings.push(CheckFinding {
            code: "resource_point_buried_in_solid".to_owned(),
            category: CheckCategory::TacticalBalance,
            severity: Severity::Error,
            message_en: format!(
                "{} `emp_resource_point`(s) are buried inside solid geometry and cannot be built on.",
                buried.len()
            ),
            message_de: format!(
                "{} `emp_resource_point`(s) stecken in einem festen Block und sind nicht bebaubar.",
                buried.len()
            ),
            target_ids: buried,
            fix: None,
        });
    }
}

fn check_tactical_fairness_and_overview(
    map: &Map,
    solids: &[SolidBox],
    findings: &mut Vec<CheckFinding>,
) {
    let be_spawns = count_class(map, "emp_info_player_imp");
    let nf_spawns = count_class(map, "emp_info_player_nf");
    if be_spawns != nf_spawns && (be_spawns > 0 || nf_spawns > 0) {
        findings.push(CheckFinding {
            code: "asymmetric_team_spawns".to_owned(),
            category: CheckCategory::TacticalBalance,
            severity: Severity::Warning,
            message_en: format!(
                "Unequal spawn counts: BE has {be_spawns} vs NF {nf_spawns} spawns."
            ),
            message_de: format!(
                "Ungleiche Spawn-Anzahl: BE hat {be_spawns} vs. NF {nf_spawns} Spawns."
            ),
            target_ids: Vec::new(),
            fix: None,
        });
    }

    let be_cv = find_origin(map, "emp_imp_commander");
    let nf_cv = find_origin(map, "emp_nf_commander");
    let res_pts: Vec<DVec3> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_resource_point"))
        .filter_map(Entity::origin)
        .collect();

    if let (Some(be), Some(nf)) = (be_cv, nf_cv)
        && !res_pts.is_empty()
    {
        let avg_be = res_pts
            .iter()
            .map(|r| r.truncate().distance(be.truncate()))
            .sum::<f64>()
            / (res_pts.len() as f64);
        let avg_nf = res_pts
            .iter()
            .map(|r| r.truncate().distance(nf.truncate()))
            .sum::<f64>()
            / (res_pts.len() as f64);
        let denom = avg_be.max(avg_nf);
        if denom > 1.0 {
            let asym = (avg_be - avg_nf).abs() / denom;
            if asym > MAX_FAIR_DISTANCE_ASYMMETRY {
                findings.push(CheckFinding {
                    code: "asymmetric_resource_distance".to_owned(),
                    category: CheckCategory::TacticalBalance,
                    severity: Severity::Warning,
                    message_en: format!(
                        "BE vs NF average resource distance is {:.1}% asymmetric (BE {:.0} HU vs NF {:.0} HU).",
                        asym * 100.0,
                        avg_be,
                        avg_nf
                    ),
                    message_de: format!(
                        "BE vs. NF Ressourcen-Abstand weicht um {:.1} % ab (BE {:.0} HU vs. NF {:.0} HU).",
                        asym * 100.0,
                        avg_be,
                        avg_nf
                    ),
                    target_ids: Vec::new(),
                    fix: None,
                });
            }
        }
    }

    check_overview_camera(map, solids, findings);
}

fn check_overview_camera(map: &Map, solids: &[SolidBox], findings: &mut Vec<CheckFinding>) {
    let mut buried = Vec::new();
    let mut bogus_scale = Vec::new();
    for ov in map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_info_map_overview"))
    {
        if let Some(origin) = ov.origin()
            && solids
                .iter()
                .any(|s| !s.is_sky && point_inside_aabb(origin, &s.aabb))
        {
            buried.push(ov.id.clone());
        }
        if prop_ci(ov, "scale").is_some() {
            bogus_scale.push(ov.id.clone());
        }
    }
    if !buried.is_empty() {
        findings.push(CheckFinding {
            code: "overview_camera_inside_solid".to_owned(),
            category: CheckCategory::TacticalBalance,
            severity: Severity::Warning,
            message_en: format!(
                "{} `emp_info_map_overview` join camera(s) sit inside solid geometry.",
                buried.len()
            ),
            message_de: format!(
                "{} `emp_info_map_overview`-Beitrittskamera(s) stecken in einem festen Block.",
                buried.len()
            ),
            target_ids: buried,
            fix: None,
        });
    }
    if !bogus_scale.is_empty() {
        findings.push(CheckFinding {
            code: "overview_non_fgd_scale_key".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Info,
            message_en: format!(
                "{} `emp_info_map_overview` entity/entities carry unused `scale` (minimap scale lives in `resource/maps/<map>.txt`; `emp_info_map_overview` is the join camera).",
                bogus_scale.len()
            ),
            message_de: format!(
                "{} `emp_info_map_overview`-Objekt(e) enthalten ungenutztes `scale` (Minimap-Skala steht in `resource/maps/<map>.txt`; `emp_info_map_overview` ist die Beitrittskamera).",
                bogus_scale.len()
            ),
            target_ids: bogus_scale,
            fix: None,
        });
    }
}

fn check_refinery_resource_links(map: &Map, findings: &mut Vec<CheckFinding>) {
    let nodes: Vec<(&Entity, Option<DVec3>, &str)> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_resource_point"))
        .map(|e| {
            let tn = prop_ci(e, "targetname").unwrap_or("").trim();
            (e, e.origin(), tn)
        })
        .collect();

    let mut missing_target = Vec::new();
    let mut broken_target = Vec::new();
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if cls != "emp_building_imp_refinery" && cls != "emp_building_nf_refinery" {
            continue;
        }
        let target = prop_ci(ent, "target").unwrap_or("").trim();
        if target.is_empty() {
            missing_target.push(ent.id.clone());
            continue;
        }
        let mut matching = nodes
            .iter()
            .filter(|(_, _, tn)| !tn.is_empty() && tn.eq_ignore_ascii_case(target))
            .peekable();
        if matching.peek().is_none() {
            broken_target.push(ent.id.clone());
            continue;
        }
        let within_snap = match ent.origin() {
            Some(ref_o) => matching.any(|(_, node_origin, _)| {
                node_origin.is_none_or(|nod_o| {
                    ref_o.truncate().distance(nod_o.truncate()) <= REFINERY_NODE_SNAP_RADIUS_HU
                })
            }),
            None => true,
        };
        if !within_snap {
            broken_target.push(ent.id.clone());
        }
    }

    if !missing_target.is_empty() {
        findings.push(CheckFinding {
            code: "refinery_missing_resource_target".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Warning,
            message_en: format!(
                "{} pre-built refinery/refineries have no `target` linking to an `emp_resource_point`.",
                missing_target.len()
            ),
            message_de: format!(
                "{} vorgebaute Raffinerie(n) haben kein `target` zu einem `emp_resource_point`.",
                missing_target.len()
            ),
            target_ids: missing_target,
            fix: None,
        });
    }
    if !broken_target.is_empty() {
        findings.push(CheckFinding {
            code: "refinery_unlinked_resource_node".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Error,
            message_en: format!(
                "{} pre-built refinery/refineries point to a missing or distant (> 128 HU) `emp_resource_point`.",
                broken_target.len()
            ),
            message_de: format!(
                "{} vorgebaute Raffinerie(n) zeigen auf einen fehlenden oder zu weit entfernten (> 128 HU) `emp_resource_point`.",
                broken_target.len()
            ),
            target_ids: broken_target,
            fix: None,
        });
    }
}

fn check_empires_fgd_keyvalues(map: &Map, findings: &mut Vec<CheckFinding>) {
    const BOGUS_PARAM_KEYS: &[&str] = &[
        "map_type",
        "num_tickets_imp",
        "num_tickets_nf",
        "start_res_imp",
        "start_res_nf",
    ];
    let mut bad_params = Vec::new();
    let mut bad_spawns = Vec::new();

    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if cls == "emp_info_params" && BOGUS_PARAM_KEYS.iter().any(|k| prop_ci(ent, k).is_some()) {
            bad_params.push(ent.id.clone());
        } else if (cls == "emp_info_player_imp" || cls == "emp_info_player_nf")
            && (prop_ci(ent, "enabled").is_some() || prop_ci(ent, "squad").is_some())
        {
            bad_spawns.push(ent.id.clone());
        }
    }

    if !bad_params.is_empty() {
        findings.push(CheckFinding {
            code: "invalid_empires_params_keys".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Error,
            message_en: format!(
                "{} `emp_info_params` entity/entities use non-FGD keys (num_tickets_*/start_res_*/map_type are ignored by Empires — use ImpReinf, NFReinf, ImpRes, NFRes, Skin).",
                bad_params.len()
            ),
            message_de: format!(
                "{} `emp_info_params`-Objekt(e) nutzen ungültige Keys (Empires ignoriert num_tickets_*/start_res_*/map_type — nutze ImpReinf, NFReinf, ImpRes, NFRes, Skin).",
                bad_params.len()
            ),
            target_ids: bad_params,
            fix: None,
        });
    }
    if !bad_spawns.is_empty() {
        findings.push(CheckFinding {
            code: "invalid_empires_spawn_keys".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Error,
            message_en: format!(
                "{} `emp_info_player_*` spawn(s) use non-FGD keys (`enabled`/`squad` are ignored by Empires — use `spawnEnabled` and `pointNumber`).",
                bad_spawns.len()
            ),
            message_de: format!(
                "{} `emp_info_player_*`-Spawn(s) nutzen ungültige Keys (`enabled`/`squad` werden von Empires ignoriert — nutze `spawnEnabled` und `pointNumber`).",
                bad_spawns.len()
            ),
            target_ids: bad_spawns,
            fix: None,
        });
    }
}

fn count_class(map: &Map, classname: &str) -> usize {
    map.entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case(classname))
        .count()
}

fn find_origin(map: &Map, classname: &str) -> Option<DVec3> {
    map.entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case(classname))
        .and_then(Entity::origin)
}
