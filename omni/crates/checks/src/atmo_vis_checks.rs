//! Paket 6.3b atmosphere, 3D-skybox fog, detail-sprite budget, rope/tracktrain target
//! resolution, and named static-light edict-efficiency checks.

use std::collections::BTreeSet;

use omni_map::{Entity, Map, detail_sprites_per_mhu2, is_water_material, vis_zone_holds_water};

use crate::model::{CheckCategory, CheckFinding, Severity, SuggestedFix};

const DETAIL_SPRITE_WARN_LIMIT: f64 = 52_000.0;
const DETAIL_SPRITE_ERROR_LIMIT: f64 = 65_535.0;
const DEFAULT_DETAIL_DENSITY_PER_MHU2: f64 = 220.0;
const FOG_MATCH_TOL_HU: f64 = 1.0;

/// Runs all Paket 6.3b atmosphere, skybox fog, detail-sprite, FX link, and static-light checks.
pub fn check_atmo_vis_63b(map: &Map) -> Vec<CheckFinding> {
    let mut findings = Vec::new();
    check_skybox_3d_fog_mismatch(map, &mut findings);
    check_detail_sprite_budget_risk(map, &mut findings);
    check_fx_target_links(map, &mut findings);
    check_named_static_light_edict_waste(map, &mut findings);
    check_water_in_vis_zone(map, &mut findings);
    findings
}

fn check_water_in_vis_zone(map: &Map, findings: &mut Vec<CheckFinding>) {
    for water in &map.blocks {
        if !water.faces.iter().any(|f| is_water_material(&f.material)) {
            continue;
        }
        let Ok(bounds) = water.bounds() else { continue };
        for zone in map
            .entities
            .iter()
            .filter(|e| vis_zone_holds_water(e, &bounds))
        {
            findings.push(CheckFinding {
                code: "water_in_vis_zone".to_owned(),
                category: CheckCategory::VisAndPortals,
                severity: Severity::Error,
                message_en: format!(
                    "Water '{}' lies inside func_viscluster '{}'. The game will not draw it; raise the zone above the water or delete it.",
                    water.id, zone.id
                ),
                message_de: format!(
                    "Wasser '{}' liegt im func_viscluster '{}'. Das Spiel zeichnet es nicht; Zone ueber das Wasser heben oder loeschen.",
                    water.id, zone.id
                ),
                target_ids: vec![water.id.clone(), zone.id.clone()],
                fix: None,
            });
        }
    }
}

fn check_skybox_3d_fog_mismatch(map: &Map, findings: &mut Vec<CheckFinding>) {
    let Some(fog_ctrl) = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
    else {
        return;
    };
    let (world_start, world_end) = (
        parse_f64(fog_ctrl, "fogstart"),
        parse_f64(fog_ctrl, "fogend"),
    );
    if world_start.is_none() && world_end.is_none() {
        return;
    }
    for cam in map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
    {
        let scale = parse_f64(cam, "scale").unwrap_or(16.0);
        let (mut mismatch, mut divided) = (false, false);
        for (world_v, cam_v) in [
            (world_start, parse_f64(cam, "fogstart")),
            (world_end, parse_f64(cam, "fogend")),
        ] {
            match (world_v, cam_v) {
                (Some(w), Some(c)) if (c - w).abs() > FOG_MATCH_TOL_HU => {
                    mismatch = true;
                    divided |= scale > 1.0 && (c * scale - w).abs() <= (w.abs() * 0.1).max(32.0);
                }
                (Some(_), None) => mismatch = true,
                _ => {}
            }
        }
        if mismatch {
            let (sev, en, de) = if divided {
                (
                    Severity::Error,
                    format!(
                        "3D skybox sky_camera '{}' fogstart/fogend appear divided by scale ({scale}); copy exact undivided values from env_fog_controller.",
                        cam.id
                    ),
                    format!(
                        "3D-Skybox sky_camera '{}' fogstart/fogend wirken durch scale ({scale}) geteilt; ungeteilte Werte aus env_fog_controller uebernehmen.",
                        cam.id
                    ),
                )
            } else {
                (
                    Severity::Warning,
                    format!(
                        "3D skybox sky_camera '{}' fogstart/fogend differ from env_fog_controller '{}'.",
                        cam.id, fog_ctrl.id
                    ),
                    format!(
                        "3D-Skybox sky_camera '{}' fogstart/fogend weichen von env_fog_controller '{}' ab.",
                        cam.id, fog_ctrl.id
                    ),
                )
            };
            findings.push(CheckFinding {
                code: "skybox_3d_fog_mismatch".to_owned(),
                category: CheckCategory::AtmosphereFog,
                severity: sev,
                message_en: en,
                message_de: de,
                target_ids: vec![cam.id.clone(), fog_ctrl.id.clone()],
                fix: Some(SuggestedFix::SyncSkyCameraFog),
            });
        }
    }
}

fn check_detail_sprite_budget_risk(map: &Map, findings: &mut Vec<CheckFinding>) {
    // The amounts below are those of the game's list, not of one a map brings along.
    let mut world = map.world_properties.iter();
    let own_list = world.any(|(key, list)| {
        let list = list.trim().to_ascii_lowercase();
        key.eq_ignore_ascii_case("detailvbsp")
            && !matches!(list.as_str(), "" | "detail.vbsp" | "detail_omni.vbsp")
    });
    if own_list {
        return;
    }
    let (mut total, mut ids) = (0.0_f64, Vec::new());
    for blk in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
    {
        if !blk.faces.iter().any(|f| f.displacement.is_some()) {
            continue;
        }
        let Ok(rec) = blk.reconstruct() else { continue };
        let mut blk_est = 0.0_f64;
        for rf in &rec.faces {
            let face = &blk.faces[rf.face_index];
            let Some(grid) = face.displacement.as_ref() else {
                continue;
            };
            let density = match detail_sprites_per_mhu2(&face.material) {
                Some(known) => known,
                None if material_emits_detail_sprites(&face.material) => {
                    DEFAULT_DETAIL_DENSITY_PER_MHU2
                }
                None => continue,
            };
            let area = polygon_area(&rf.vertices);
            let alpha_w = if grid.alphas.is_empty() {
                1.0
            } else {
                let mean = grid.alphas.iter().map(|&a| f64::from(a)).sum::<f64>()
                    / grid.alphas.len() as f64;
                (1.0 - mean / 255.0).clamp(0.15, 1.0)
            };
            blk_est += area * density * 1e-6 * alpha_w;
        }
        if blk_est > 0.0 {
            total += blk_est;
            ids.push(blk.id.clone());
        }
    }
    if total <= DETAIL_SPRITE_WARN_LIMIT {
        return;
    }
    let est = total.round() as u64;
    findings.push(CheckFinding {
        code: "detail_sprite_budget_risk".to_owned(),
        category: CheckCategory::SourceBudgets,
        severity: if total >= DETAIL_SPRITE_ERROR_LIMIT {
            Severity::Error
        } else {
            Severity::Warning
        },
        message_en: format!(
            "Too much automatic grass for the compiler: about {est} sprites, VBSP aborts above 65535. Use a ground material without grass (for example NATURE/BLENDROCKGRASS004A) on part of the terrain."
        ),
        message_de: format!(
            "Zu viel automatisches Gras für den Compiler: etwa {est} Büschel, VBSP bricht ab 65535 ab. Nimm auf einem Teil des Geländes ein Bodenmaterial ohne Gras (zum Beispiel NATURE/BLENDROCKGRASS004A)."
        ),
        target_ids: ids,
        fix: None,
    });
}

fn check_fx_target_links(map: &Map, findings: &mut Vec<CheckFinding>) {
    let names: BTreeSet<String> = map
        .entities
        .iter()
        .filter_map(|e| prop_ci(e, "targetname"))
        .map(str::to_ascii_lowercase)
        .collect();
    let (mut bad_train, mut missing_train, mut bad_rope) = (Vec::new(), Vec::new(), Vec::new());
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        match cls.as_str() {
            "func_tracktrain" => match prop_ci(ent, "target") {
                Some(t) if !names.contains(&t.to_ascii_lowercase()) => {
                    bad_train.push(ent.id.clone())
                }
                None => missing_train.push(ent.id.clone()),
                _ => {}
            },
            "path_track" => {
                if let Some(t) = prop_ci(ent, "target")
                    && !names.contains(&t.to_ascii_lowercase())
                {
                    bad_train.push(ent.id.clone());
                }
            }
            "move_rope" | "keyframe_rope" => {
                if let Some(nk) = prop_ci(ent, "NextKey")
                    && !names.contains(&nk.to_ascii_lowercase())
                {
                    bad_rope.push(ent.id.clone());
                }
            }
            _ => {}
        }
    }
    if !bad_train.is_empty() || !missing_train.is_empty() {
        let sev = if bad_train.is_empty() {
            Severity::Warning
        } else {
            Severity::Error
        };
        bad_train.extend(missing_train);
        findings.push(CheckFinding {
            code: "tracktrain_broken_target".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: sev,
            message_en: format!("{} tracktrain/path_track entity/entities have missing or unresolved `target` links.", bad_train.len()),
            message_de: format!("{} tracktrain-/path_track-Objekt(e) haben fehlende oder ungueltige `target`-Verweise.", bad_train.len()),
            target_ids: bad_train,
            fix: None,
        });
    }
    if !bad_rope.is_empty() {
        findings.push(CheckFinding {
            code: "rope_broken_nextkey".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Error,
            message_en: format!(
                "{} rope entity/entities reference a missing `NextKey` targetname.",
                bad_rope.len()
            ),
            message_de: format!(
                "{} Seil-Objekt(e) verweisen auf ein fehlendes `NextKey`-Ziel.",
                bad_rope.len()
            ),
            target_ids: bad_rope,
            fix: None,
        });
    }
}

/// A light that something switches on or off needs its name.
fn is_switched(map: &Map, name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    let mut wires = map.entities.iter().flat_map(|e| &e.connections);
    wires.any(|c| {
        let target = c.target.trim().to_ascii_lowercase();
        match target.strip_suffix('*') {
            Some(start) => name.starts_with(start),
            None => name == target,
        }
    })
}

fn check_named_static_light_edict_waste(map: &Map, findings: &mut Vec<CheckFinding>) {
    let ids: Vec<String> = map
        .entities
        .iter()
        .filter(|e| {
            let c = e.classname.trim();
            (c.eq_ignore_ascii_case("light")
                || c.eq_ignore_ascii_case("light_spot")
                || c.eq_ignore_ascii_case("light_projected")
                || c.eq_ignore_ascii_case("light_directional"))
                && prop_ci(e, "targetname").is_some_and(|name| !is_switched(map, name))
        })
        .map(|e| e.id.clone())
        .collect();
    if ids.is_empty() {
        return;
    }
    findings.push(CheckFinding {
        code: "named_static_light_edict_waste".to_owned(),
        category: CheckCategory::EdictsAndVehicles,
        severity: Severity::Info,
        message_en: format!(
            "{} static light/light_spot entity/entities carry a `targetname`; leave static lights unnamed to bake at 0 runtime edicts.",
            ids.len()
        ),
        message_de: format!(
            "{} statische light-/light_spot-Objekt(e) haben ein `targetname`; unbenannte Lichter baken mit 0 Laufzeit-Edicts.",
            ids.len()
        ),
        target_ids: ids,
        fix: None,
    });
}

fn material_emits_detail_sprites(material: &str) -> bool {
    let low = material.trim().to_ascii_lowercase().replace('\\', "/");
    if low.starts_with("tools/")
        || ["nodraw", "concrete", "asphalt", "metal", "water", "skybox_"]
            .iter()
            .any(|ex| low.contains(ex) && !low.contains("skybox_forest"))
    {
        return false;
    }
    [
        "grass", "nature", "blend", "forest", "dirt", "mud", "moss", "snow", "sand", "detail",
        "ground", "soil", "meadow",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

fn polygon_area(verts: &[glam::DVec3]) -> f64 {
    if verts.len() < 3 {
        return 0.0;
    }
    let v0 = verts[0];
    (1..(verts.len() - 1))
        .map(|i| (verts[i] - v0).cross(verts[i + 1] - v0).length())
        .sum::<f64>()
        * 0.5
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

fn parse_f64(ent: &Entity, key: &str) -> Option<f64> {
    prop_ci(ent, key)?
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}
