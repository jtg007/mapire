//! Hard Source Engine rules, Empires entity completeness, and prop/model audits.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{
    CheckContext, Entity, FOLIAGE_VRAD_FLAGS, Map, ROCKCLIFF_SAFE_SKIN, SCALE_SOURCE_MODEL_KEY,
    check_banned_static_prop, is_foliage_model, is_rockcliff_cluster_skin0, normalize_model_path,
};

use crate::common_mistakes::{is_master_fog, of_class};
use crate::model::{CheckCategory, CheckConfig, CheckFinding, Severity, SuggestedFix};

pub const MIN_SAFE_FARZ_HU: u32 = 49_152;

const SP_ONLY_CLASSES: &[&str] = &[
    "info_node",
    "info_node_air",
    "info_node_hint",
    "info_node_air_hint",
    "info_node_climb",
    "point_viewcontrol",
];

const REQUIRED_EMPIRES_BASE: &[(&str, usize)] = &[
    ("emp_info_params", 1),
    ("emp_info_map_overview", 1),
    ("light_environment", 1),
    ("emp_imp_commander", 1),
    ("emp_nf_commander", 1),
    ("emp_building_imp_barracks", 1),
    ("emp_building_nf_barracks", 1),
    ("emp_building_imp_refinery", 1),
    ("emp_building_nf_refinery", 1),
    ("emp_resource_point", 2),
    ("emp_resource_point_prop", 2),
    ("emp_info_player_imp", 4),
    ("emp_info_player_nf", 4),
];

/// Maps for soldiers alone, such as the official `con_` maps, have none of these.
const ONLY_WITH_COMMANDER: &[&str] = &[
    "emp_imp_commander",
    "emp_nf_commander",
    "emp_building_imp_barracks",
    "emp_building_nf_barracks",
    "emp_building_imp_refinery",
    "emp_building_nf_refinery",
    "emp_resource_point",
    "emp_resource_point_prop",
];

/// Run atmosphere/fog, required Empires entities, MP performance, and prop checks.
pub fn check_empires_rules(map: &Map, config: &CheckConfig, findings: &mut Vec<CheckFinding>) {
    check_empires_rules_with_context(map, config, &CheckContext::default(), findings);
}

/// Run atmosphere/fog, required Empires entities, MP performance, and prop checks with `CheckContext`.
pub fn check_empires_rules_with_context(
    map: &Map,
    config: &CheckConfig,
    ctx: &CheckContext,
    findings: &mut Vec<CheckFinding>,
) {
    check_fog_and_sky_camera(map, findings);
    check_required_empires_entities(map, config, findings);
    check_mp_and_sp_entities(map, findings);
    check_props_and_models(map, ctx, findings);
}

fn compute_safe_farz(map: &Map) -> u32 {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for blk in &map.blocks {
        if let Ok(b) = blk.bounds() {
            min = min.min(b.min);
            max = max.max(b.max);
            any = true;
        }
    }
    if !any {
        return MIN_SAFE_FARZ_HU;
    }
    let diag = (max - min).length();
    let needed = (diag + 8192.0).ceil();
    if needed.is_finite() && needed > f64::from(MIN_SAFE_FARZ_HU) {
        needed as u32
    } else {
        MIN_SAFE_FARZ_HU
    }
}

fn check_fog_and_sky_camera(map: &Map, findings: &mut Vec<CheckFinding>) {
    let safe_farz = compute_safe_farz(map);
    let mut fog_controllers: Vec<&Entity> = of_class(map, "env_fog_controller").collect();
    fog_controllers.sort_by_key(|e| is_master_fog(e)); // the master comes last: its values count below
    let has_master = fog_controllers.last().is_some_and(|e| is_master_fog(e));

    if fog_controllers.is_empty() {
        findings.push(CheckFinding {
            code: "missing_fog_controller".to_owned(),
            category: CheckCategory::AtmosphereFog,
            severity: Severity::Warning,
            message_en: format!(
                "No env_fog_controller found. Add a master controller with fogenable=1, spawnflags=1, and farz>={safe_farz} to prevent Empires' ~28,378 HU black far-clip."
            ),
            message_de: format!(
                "Kein env_fog_controller vorhanden. Füge einen Master-Controller mit fogenable=1, spawnflags=1 und farz>={safe_farz} hinzu, sonst schneidet Empires ab ~28.378 HU schwarz ab."
            ),
            target_ids: Vec::new(),
            fix: Some(SuggestedFix::FixFogController { farz: safe_farz }),
        });
    }

    let mut world_fog_start: Option<f64> = None;
    let mut world_fog_end: Option<f64> = None;
    let mut world_fog_enabled = true;

    for fog in &fog_controllers {
        let enabled = prop_ci(fog, "fogenable").unwrap_or("0").trim() == "1";
        let spawnflags: u32 = prop_ci(fog, "spawnflags")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        let is_master = (spawnflags & 1) != 0;
        let farz: Option<f64> = prop_ci(fog, "farz").and_then(|v| v.trim().parse().ok());
        world_fog_enabled = enabled;
        world_fog_start = prop_ci(fog, "fogstart").and_then(|v| v.trim().parse().ok());
        world_fog_end = prop_ci(fog, "fogend").and_then(|v| v.trim().parse().ok());

        match farz {
            None => findings.push(CheckFinding {
                code: "farz_unset".to_owned(),
                category: CheckCategory::AtmosphereFog,
                severity: Severity::Error,
                message_en: format!(
                    "env_fog_controller `{}` is missing `farz` (must be >= {safe_farz} HU).",
                    fog.id
                ),
                message_de: format!(
                    "Bei env_fog_controller `{}` fehlt `farz` (muss >= {safe_farz} HU sein).",
                    fog.id
                ),
                target_ids: vec![fog.id.clone()],
                fix: Some(SuggestedFix::FixFogController { farz: safe_farz }),
            }),
            Some(v) if !v.is_finite() || v <= 0.0 => findings.push(CheckFinding {
                code: "farz_non_positive_trap".to_owned(),
                category: CheckCategory::AtmosphereFog,
                severity: Severity::Error,
                message_en: format!(
                    "env_fog_controller `{}` has farz={v} (<= 0 / -1 clips Empires maps to black at ~28,378 HU!). Set farz >= {safe_farz}.",
                    fog.id
                ),
                message_de: format!(
                    "env_fog_controller `{}` hat farz={v} (<= 0 / -1 schneidet Empires-Karten ab ~28.378 HU schwarz ab!). Setze farz >= {safe_farz}.",
                    fog.id
                ),
                target_ids: vec![fog.id.clone()],
                fix: Some(SuggestedFix::FixFogController { farz: safe_farz }),
            }),
            Some(v) if (v as u32) < safe_farz => findings.push(CheckFinding {
                code: "farz_too_small".to_owned(),
                category: CheckCategory::AtmosphereFog,
                severity: Severity::Error,
                message_en: format!(
                    "env_fog_controller `{}` farz={v:.0} is below safe map diagonal ({safe_farz} HU).",
                    fog.id
                ),
                message_de: format!(
                    "env_fog_controller `{}` farz={v:.0} liegt unter der sicheren Kartendiagonale ({safe_farz} HU).",
                    fog.id
                ),
                target_ids: vec![fog.id.clone()],
                fix: Some(SuggestedFix::FixFogController { farz: safe_farz }),
            }),
            _ => {}
        }

        if !has_master && (!enabled || !is_master) {
            findings.push(CheckFinding {
                code: "fog_not_master_or_disabled".to_owned(),
                category: CheckCategory::AtmosphereFog,
                severity: Severity::Warning,
                message_en: format!(
                    "env_fog_controller `{}` must set fogenable=1 and spawnflags=1 (Master).",
                    fog.id
                ),
                message_de: format!(
                    "env_fog_controller `{}` muss fogenable=1 und spawnflags=1 (Master) setzen.",
                    fog.id
                ),
                target_ids: vec![fog.id.clone()],
                fix: Some(SuggestedFix::FixFogController { farz: safe_farz }),
            });
        }
    }

    let sky_cams: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .collect();
    if sky_cams.len() > 1 {
        findings.push(CheckFinding {
            code: "duplicate_sky_camera".to_owned(),
            category: CheckCategory::AtmosphereFog,
            severity: Severity::Error,
            message_en: format!(
                "{} sky_camera entities found (at most 1 allowed).",
                sky_cams.len()
            ),
            message_de: format!(
                "{} sky_camera-Objekte gefunden (höchstens 1 erlaubt).",
                sky_cams.len()
            ),
            target_ids: sky_cams.iter().map(|e| e.id.clone()).collect(),
            fix: None,
        });
    }
    for cam in sky_cams {
        let scale: f64 = prop_ci(cam, "scale")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16.0);
        let cam_en = prop_ci(cam, "fogenable").unwrap_or("0").trim() == "1";
        let cam_start: Option<f64> = prop_ci(cam, "fogstart").and_then(|v| v.trim().parse().ok());
        let cam_end: Option<f64> = prop_ci(cam, "fogend").and_then(|v| v.trim().parse().ok());

        let mut mismatch = cam_en != world_fog_enabled;
        let mut divided_by_scale = false;
        if let (Some(ws), Some(cs)) = (world_fog_start, cam_start)
            && (cs - ws).abs() > 32.0
        {
            mismatch = true;
            if scale > 1.0 && (cs * scale - ws).abs() < (ws * 0.15).max(64.0) {
                divided_by_scale = true;
            }
        }
        if let (Some(we), Some(ce)) = (world_fog_end, cam_end)
            && (ce - we).abs() > 64.0
        {
            mismatch = true;
            if scale > 1.0 && (ce * scale - we).abs() < (we * 0.15).max(128.0) {
                divided_by_scale = true;
            }
        }
        if mismatch {
            findings.push(CheckFinding {
                code: "sky_camera_fog_mismatch".to_owned(),
                category: CheckCategory::AtmosphereFog,
                severity: if divided_by_scale {
                    Severity::Error
                } else {
                    Severity::Warning
                },
                message_en: if divided_by_scale {
                    format!(
                        "sky_camera `{}` fog distances appear divided by scale ({scale}) — Source divides internally! Use exact undivided world fogstart/fogend.",
                        cam.id
                    )
                } else {
                    format!(
                        "sky_camera `{}` fog settings do not match env_fog_controller (use exact undivided world distances).",
                        cam.id
                    )
                },
                message_de: if divided_by_scale {
                    format!(
                        "sky_camera `{}` Nebeldistanzen wirken durch Scale ({scale}) geteilt — Source teilt intern! Nutze ungeteilte Weltwerte.",
                        cam.id
                    )
                } else {
                    format!(
                        "sky_camera `{}` Nebelwerte passen nicht zum env_fog_controller (ungeteilte Weltwerte verwenden).",
                        cam.id
                    )
                },
                target_ids: vec![cam.id.clone()],
                fix: Some(SuggestedFix::SyncSkyCameraFog),
            });
        }
    }
}

fn check_required_empires_entities(
    map: &Map,
    config: &CheckConfig,
    findings: &mut Vec<CheckFinding>,
) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for ent in &map.entities {
        *counts
            .entry(ent.classname.trim().to_ascii_lowercase())
            .or_insert(0) += 1;
    }

    // Players spawn at a finished barracks. Only teams without one need spawn points.
    let spawns_at_barracks = |cls: &str| {
        let Some(team) = cls.strip_prefix("emp_info_player_") else {
            return false;
        };
        let barracks = format!("emp_building_{team}_barracks");
        map.entities.iter().any(|e| {
            let unbuilt = |(k, v): (&String, &String)| {
                k.eq_ignore_ascii_case("startBuilt") && v.trim() == "0"
            };
            e.classname.trim().eq_ignore_ascii_case(&barracks) && !e.properties.iter().any(unbuilt)
        })
    };

    let is_on_foot = is_on_foot(map);

    for &(cls, min_req) in REQUIRED_EMPIRES_BASE {
        if spawns_at_barracks(cls) || is_on_foot && ONLY_WITH_COMMANDER.contains(&cls) {
            continue;
        }
        let actual = counts.get(cls).copied().unwrap_or(0);
        if actual < min_req {
            let missing = min_req - actual;
            findings.push(CheckFinding {
                code: format!("missing_required_{cls}"),
                category: CheckCategory::EmpiresRules,
                severity: Severity::Warning,
                message_en: format!(
                    "Empires requires at least {min_req}× `{cls}` (found {actual})."
                ),
                message_de: format!(
                    "Empires benötigt mindestens {min_req}× `{cls}` (gefunden: {actual})."
                ),
                target_ids: Vec::new(),
                fix: Some(SuggestedFix::AddMissingEntityHint {
                    classname: cls.to_owned(),
                    missing_count: missing,
                }),
            });
        }
    }

    let target_players = config.clamped_players();
    let recommended_spawns = (target_players / 4).clamp(4, 16) as usize;
    for (cls, team) in [("emp_info_player_imp", "BE"), ("emp_info_player_nf", "NF")] {
        let actual = counts.get(cls).copied().unwrap_or(0);
        if actual >= 4 && actual < recommended_spawns && !spawns_at_barracks(cls) {
            findings.push(CheckFinding {
                code: format!("spawn_capacity_low_{cls}"),
                category: CheckCategory::EmpiresRules,
                severity: Severity::Info,
                message_en: format!(
                    "{team} has {actual} `{cls}` spawn(s); for {target_players}p, {recommended_spawns}+ spawns per team are recommended."
                ),
                message_de: format!(
                    "{team} hat {actual} `{cls}`-Spawns; für {target_players} Spieler werden {recommended_spawns}+ pro Team empfohlen."
                ),
                target_ids: Vec::new(),
                fix: Some(SuggestedFix::AddMissingEntityHint {
                    classname: cls.to_owned(),
                    missing_count: recommended_spawns - actual,
                }),
            });
        }
    }
}

fn check_mp_and_sp_entities(map: &Map, findings: &mut Vec<CheckFinding>) {
    let mut phys_mp = Vec::new();
    let mut sp_only = Vec::new();
    // Walking NPCs (the Empires build still has them) find their way over info_node only.
    let has_npcs = map.entities.iter().any(|ent| {
        let cls = ent.classname.trim().to_ascii_lowercase();
        cls == "generic_actor" || cls.starts_with("npc_")
    });

    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        if cls == "prop_physics_multiplayer" {
            phys_mp.push(ent.id.clone());
        } else if SP_ONLY_CLASSES.contains(&cls.as_str())
            && !(has_npcs && cls.starts_with("info_node"))
        {
            sp_only.push(ent.id.clone());
        }
    }

    if !phys_mp.is_empty() {
        findings.push(CheckFinding {
            code: "multiplayer_prop_physics_debris".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Warning,
            message_en: format!(
                "{} `prop_physics_multiplayer` entity/entities burn networked edicts and snag vehicles.",
                phys_mp.len()
            ),
            message_de: format!(
                "{} `prop_physics_multiplayer`-Objekt(e) verbrauchen Edicts und blockieren Panzer.",
                phys_mp.len()
            ),
            target_ids: phys_mp,
            fix: None,
        });
    }
    if !sp_only.is_empty() {
        findings.push(CheckFinding {
            code: "singleplayer_only_entities".to_owned(),
            category: CheckCategory::EmpiresRules,
            severity: Severity::Warning,
            message_en: format!(
                "{} singleplayer-only entity/entities (info_node without NPCs / point_viewcontrol) do not belong in Empires MP.",
                sp_only.len()
            ),
            message_de: format!(
                "{} Einzelspieler-Objekt(e) (info_node ohne NPCs / point_viewcontrol) gehören nicht in Empires-MP-Karten.",
                sp_only.len()
            ),
            target_ids: sp_only,
            fix: None,
        });
    }
}

fn check_props_and_models(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    let mut banned = Vec::new();
    let mut rockcliff0 = Vec::new();
    let mut foliage_no_vrad = Vec::new();
    let mut no_fade = Vec::new();

    for ent in &map.entities {
        let Some(model) = prop_ci(ent, "model") else {
            continue;
        };
        let norm = normalize_model_path(model);
        if norm.is_empty() {
            continue;
        }
        let skin: i32 = prop_ci(ent, "skin")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        let non_static_mdl = ent.classname.eq_ignore_ascii_case("prop_static")
            && ctx
                .model_bounds
                .get(&norm)
                .is_some_and(|h| !h.static_prop_ok);
        let is_emp_ammo_crate_default = ent.classname.eq_ignore_ascii_case("emp_imp_ammo_crate")
            && norm.contains("imp_crateammo");
        if (!is_emp_ammo_crate_default
            && check_banned_static_prop(&norm, ROCKCLIFF_SAFE_SKIN).is_some())
            || non_static_mdl
        {
            banned.push(ent.id.clone());
        } else if is_rockcliff_cluster_skin0(&norm, skin) {
            rockcliff0.push(ent.id.clone());
        }
        if ent.classname.eq_ignore_ascii_case("prop_static") {
            let source_foliage = prop_ci(ent, SCALE_SOURCE_MODEL_KEY)
                .map(normalize_model_path)
                .is_some_and(|src| !src.is_empty() && is_foliage_model(&src));
            if is_foliage_model(&norm) || source_foliage {
                let dss = prop_ci(ent, "disableselfshadowing").unwrap_or("0").trim() == "1";
                let ign = prop_ci(ent, "ignorenormals").unwrap_or("0").trim() == "1";
                if !dss || !ign {
                    foliage_no_vrad.push(ent.id.clone());
                }
            }
            let is_silhouette = norm.contains("rockcliff_cluster")
                || norm.contains("cliff_rock")
                || norm.contains("mountain");
            let fmax: f64 = prop_ci(ent, "fademaxdist")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0.0);
            if !is_silhouette && fmax <= 0.0 {
                no_fade.push(ent.id.clone());
            }
        }
    }

    if !banned.is_empty() {
        findings.push(CheckFinding {
            code: "banned_prop_models".to_owned(),
            category: CheckCategory::PropsAndModels,
            severity: Severity::Error,
            message_en: format!(
                "{} audited broken/banned model(s) detected (lighttree04, palms/palm01-04, imp_crateammo, etc.).",
                banned.len()
            ),
            message_de: format!(
                "{} gesperrte(s)/fehlerhafte(s) Modell(e) erkannt (lighttree04, palms/palm01-04, imp_crateammo usw.).",
                banned.len()
            ),
            target_ids: banned,
            fix: None,
        });
    }
    if !rockcliff0.is_empty() {
        findings.push(CheckFinding {
            code: "rockcliff_cluster_skin0".to_owned(),
            category: CheckCategory::PropsAndModels,
            severity: Severity::Error,
            message_en: format!(
                "{} `rockcliff_cluster*` prop(s) use broken $ssbump skin 0 — switch to skin 2.",
                rockcliff0.len()
            ),
            message_de: format!(
                "{} `rockcliff_cluster*`-Prop(s) nutzen fehlerhaften $ssbump-Skin 0 — bitte auf Skin 2 umstellen.",
                rockcliff0.len()
            ),
            target_ids: rockcliff0.clone(),
            fix: Some(SuggestedFix::SetEntityProperty {
                entity_ids: rockcliff0,
                key: "skin".to_owned(),
                value: "2".to_owned(),
            }),
        });
    }
    if !foliage_no_vrad.is_empty() {
        findings.push(CheckFinding {
            code: "foliage_missing_vrad_flags".to_owned(),
            category: CheckCategory::PropsAndModels,
            severity: Severity::Warning,
            message_en: format!(
                "{} foliage prop(s) are missing disableselfshadowing=1 and ignorenormals=1 (black canopies under VRAD).",
                foliage_no_vrad.len()
            ),
            message_de: format!(
                "{} Pflanzen-Prop(s) fehlen disableselfshadowing=1 und ignorenormals=1 (schwarze Kronen in VRAD).",
                foliage_no_vrad.len()
            ),
            target_ids: foliage_no_vrad.clone(),
            fix: Some(SuggestedFix::SetEntityProperties {
                entity_ids: foliage_no_vrad,
                properties: FOLIAGE_VRAD_FLAGS
                    .iter()
                    .map(|&(k, v)| (k.to_owned(), v.to_owned()))
                    .collect(),
            }),
        });
    }
    if !no_fade.is_empty() {
        findings.push(CheckFinding {
            code: "props_without_fade_distance".to_owned(),
            category: CheckCategory::PropsAndModels,
            severity: Severity::Info,
            message_en: format!(
                "{} prop_static(s) have no fademaxdist configured (reduces 64p FPS).",
                no_fade.len()
            ),
            message_de: format!(
                "{} prop_static(s) haben kein fademaxdist gesetzt (senkt 64p-FPS).",
                no_fade.len()
            ),
            target_ids: no_fade.clone(),
            fix: Some(SuggestedFix::SetEntityProperty {
                entity_ids: no_fade,
                key: "fademaxdist".to_owned(),
                value: "9800".to_owned(),
            }),
        });
    }
}

/// Teams on foot that fight for flags need no commander and nothing to build.
pub(crate) fn is_on_foot(map: &Map) -> bool {
    let has = |class: &str| {
        let mut all = map.entities.iter();
        all.any(|e| e.classname.trim().eq_ignore_ascii_case(class))
    };
    has("emp_cap_point")
        && has("emp_info_player_nf")
        && has("emp_info_player_imp")
        && !ONLY_WITH_COMMANDER.iter().any(|class| has(class))
}

/// Lower-case names of everything that a `point_template` holds back until it is needed.
pub(crate) fn names_in_templates(map: &Map) -> BTreeSet<String> {
    let is_template = |e: &&Entity| {
        // Flag 1 leaves the originals on the map.
        let flags = prop_ci(e, "spawnflags").and_then(|v| v.trim().parse::<u32>().ok());
        e.classname.trim().eq_ignore_ascii_case("point_template") && flags.unwrap_or(0) & 1 == 0
    };
    let templates = map.entities.iter().filter(is_template);
    templates
        .flat_map(|e| &e.properties)
        .filter(|(key, _)| {
            let key = key.to_ascii_lowercase();
            key.strip_prefix("template")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
        .map(|(_, name)| name.trim().to_ascii_lowercase())
        .collect()
}

pub(crate) fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}
