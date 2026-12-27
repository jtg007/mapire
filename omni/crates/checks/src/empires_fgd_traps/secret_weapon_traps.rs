//! Secret-Weapon Empires FGD & 64p runtime trap guardians (9 audited Source 2013 traps).

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Entity, IoConnection, Map, is_water_material};

use super::push_empires_finding;
use crate::empires::prop_ci;
use crate::model::{CheckFinding, Severity, SuggestedFix};

const TOOL_NODRAW: &str = "TOOLS/TOOLSNODRAW";
const WATER_ANALOG_TOP_MIN_NZ: f64 = 0.5;
const MAX_PARENT_CHAIN_DEPTH: usize = 16;

const VALID_EMPIRES_CHASSIS_NAMES: &[&str] = &[
    "!Any",
    "NF Jeep",
    "Imperial Jeep",
    "NF APC",
    "Imperial APC",
    "NF Light Tank",
    "Imperial AFV",
    "NF Med Tank",
    "Imperial Med Tank",
    "NF Medium Tank",
    "Imperial Medium Tank",
    "NF Heavy Tank",
    "Imperial Heavy Tank",
    "NF Aty Tank",
    "Imperial Arty Tank",
    "NF Commander",
    "Imperial Commander",
    "NF Fighter",
    "Imperial Fighter",
    "NF Falcon",
];

const MOVING_BRUSH_CLASSES: &[&str] = &[
    "func_tracktrain",
    "func_movelinear",
    "func_rotating",
    "func_door",
    "func_door_rotating",
];

/// Runs all 9 Secret-Weapon FGD and 64-player trap guardians.
pub(crate) fn check_secret_weapon_traps(map: &Map, findings: &mut Vec<CheckFinding>) {
    check_vphysics_set_linear_force_angles(map, findings);
    check_eng_map_brush_destroy_input(map, findings);
    check_chassis_filter_invalid_name(map, findings);
    check_momentary_rot_button_filtername(map, findings);
    check_resource_drain_addoutput(map, findings);
    check_moving_vehicle_spawn_brush(map, findings);
    check_color_correction_volume_portal(map, findings);
    check_water_analog_cheap_and_nodraw(map, findings);
    check_research_listener_brittle_name(map, findings);
}

fn check_vphysics_set_linear_force_angles(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (ids, samples) = collect_bad_io_sources(
        map,
        "trigger_vphysics_motion",
        "SetLinearForceAngles",
        |_| true,
    );
    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "vphysics_set_linear_force_angles_trap",
        Severity::Error,
        format!(
            "{n} entity/entities fire `SetLinearForceAngles` at `trigger_vphysics_motion` — commented out in `halflife2.fgd`; use signed `SetLinearForce` instead: {detail}."
        ),
        format!(
            "{n} Entität(en) feuern `SetLinearForceAngles` auf `trigger_vphysics_motion` — in `halflife2.fgd` auskommentiert; stattdessen vorzeichenbehaftetes `SetLinearForce` nutzen: {detail}."
        ),
        ids,
        None,
    );
}

fn check_eng_map_brush_destroy_input(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (ids, samples) = collect_bad_io_sources(map, "emp_eng_map_brush", "Destroy", |_| true);
    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "eng_map_brush_destroy_input_trap",
        Severity::Error,
        format!(
            "{n} entity/entities fire nonexistent `Destroy` input at `emp_eng_map_brush` (`empires.fgd` exposes `InputDisable`, not `Destroy`): {detail}."
        ),
        format!(
            "{n} Entität(en) feuern den nicht existierenden Input `Destroy` auf `emp_eng_map_brush` (`empires.fgd` bietet `InputDisable`, nicht `Destroy`): {detail}."
        ),
        ids,
        None,
    );
}

fn check_chassis_filter_invalid_name(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (mut invalid_ids, mut nf_arty_ids, mut samples) = (Vec::new(), Vec::new(), Vec::new());
    let mut nf_arty_key: Option<&'static str> = None;

    for ent in &map.entities {
        if !is_class(ent, "emp_filter_activator_chassisname") {
            continue;
        }
        let (key_used, raw) = if let Some(v) = prop_ci(ent, "filterchassisname") {
            ("filterchassisname", v)
        } else if let Some(v) = prop_ci(ent, "ChassisName") {
            ("ChassisName", v)
        } else {
            ("ChassisName", "")
        };
        let val = raw.trim();
        if VALID_EMPIRES_CHASSIS_NAMES.contains(&val) {
            continue;
        }
        invalid_ids.push(ent.id.clone());
        if val.eq_ignore_ascii_case("NF Arty Tank") {
            nf_arty_ids.push(ent.id.clone());
            nf_arty_key.get_or_insert(key_used);
        }
        if samples.len() < 4 {
            samples.push(format!("`{}` ({key_used}=`{val}`)", ent.id));
        }
    }
    if invalid_ids.is_empty() {
        return;
    }
    let fix = (!nf_arty_ids.is_empty()).then(|| SuggestedFix::SetEntityProperty {
        entity_ids: nf_arty_ids,
        key: nf_arty_key.unwrap_or("ChassisName").to_owned(),
        value: "NF Aty Tank".to_owned(),
    });
    let (n, detail) = (invalid_ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "chassis_filter_invalid_name_trap",
        Severity::Error,
        format!(
            "{n} `emp_filter_activator_chassisname` entity/entities use an invalid Empires chassis name (exact FGD spelling is `NF Aty Tank` without `r`): {detail}."
        ),
        format!(
            "{n} `emp_filter_activator_chassisname`-Entität(en) nutzen einen ungültigen Empires-Chassis-Namen (exakte FGD-Schreibweise `NF Aty Tank` ohne `r`): {detail}."
        ),
        invalid_ids,
        fix,
    );
}

fn check_momentary_rot_button_filtername(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (mut ids, mut samples) = (Vec::new(), Vec::new());
    for ent in &map.entities {
        if !is_class(ent, "momentary_rot_button") {
            continue;
        }
        if let Some(filter) = prop_ci(ent, "filtername").map(str::trim)
            && !filter.is_empty()
        {
            ids.push(ent.id.clone());
            if samples.len() < 4 {
                samples.push(format!("`{}` (filtername=`{filter}`)", ent.id));
            }
        }
    }
    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "momentary_rot_button_filtername_trap",
        Severity::Warning,
        format!(
            "{n} `momentary_rot_button` entity/entities set `filtername`, which `base.fgd` ignores — gate booth access with `emp_infantry_restrict` + `Lock`/`Unlock`: {detail}."
        ),
        format!(
            "{n} `momentary_rot_button`-Entität(en) setzen `filtername`, was `base.fgd` ignoriert — Zugang über `emp_infantry_restrict` + `Lock`/`Unlock` steuern: {detail}."
        ),
        ids,
        None,
    );
}

fn check_resource_drain_addoutput(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (ids, samples) =
        collect_bad_io_sources(map, "emp_logic_resource_drain", "AddOutput", |param| {
            let p = param.to_ascii_lowercase();
            p.contains("drainamount") || p.contains("resourcelimit")
        });
    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "resource_drain_addoutput_trap",
        Severity::Warning,
        format!(
            "{n} entity/entities mutate `DrainAmount`/`ResourceLimit` on `emp_logic_resource_drain` via `AddOutput` (unverified at runtime) — use paired standby drainers toggled via `Enable`/`Disable`: {detail}."
        ),
        format!(
            "{n} Entität(en) ändern `DrainAmount`/`ResourceLimit` auf `emp_logic_resource_drain` per `AddOutput` (zur Laufzeit unbestätigt) — gepaarte Standby-Drainer über `Enable`/`Disable` umschalten: {detail}."
        ),
        ids,
        None,
    );
}

fn check_moving_vehicle_spawn_brush(map: &Map, findings: &mut Vec<CheckFinding>) {
    let mut by_targetname: BTreeMap<String, Vec<&Entity>> = BTreeMap::new();
    for ent in &map.entities {
        if let Some(tn) = prop_ci(ent, "targetname").map(str::trim)
            && !tn.is_empty()
        {
            by_targetname
                .entry(tn.to_ascii_lowercase())
                .or_default()
                .push(ent);
        }
    }

    let (mut ids, mut samples) = (Vec::new(), Vec::new());
    for ent in &map.entities {
        if !is_class(ent, "emp_vehicle_spawn_brush") {
            continue;
        }
        let Some(parent_raw) = prop_ci(ent, "parentname").map(str::trim) else {
            continue;
        };
        if !parent_raw.is_empty()
            && let Some(mover_cls) = find_moving_brush_ancestor(parent_raw, &by_targetname)
        {
            ids.push(ent.id.clone());
            if samples.len() < 4 {
                samples.push(format!("`{}` -> `{parent_raw}` ({mover_cls})", ent.id));
            }
        }
    }
    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "moving_vehicle_spawn_brush_trap",
        Severity::Error,
        format!(
            "{n} `emp_vehicle_spawn_brush` entity/entities are parented to a moving brush, causing 64p vehicle spawn jitter and clipping — keep spawn brushes world-anchored and toggle via `Enable`/`Disable`: {detail}."
        ),
        format!(
            "{n} `emp_vehicle_spawn_brush`-Entität(en) sind an einen beweglichen Brush gebunden, was bei 64 Spielern Fahrzeug-Spawn-Jitter und Clipping verursacht — Spawn-Brushes weltverankert lassen und über `Enable`/`Disable` schalten: {detail}."
        ),
        ids,
        None,
    );
}

fn find_moving_brush_ancestor(
    start_parent: &str,
    by_targetname: &BTreeMap<String, Vec<&Entity>>,
) -> Option<String> {
    let mut frontier = vec![start_parent.to_ascii_lowercase()];
    let mut visited = BTreeSet::new();
    for _ in 0..MAX_PARENT_CHAIN_DEPTH {
        let mut next = Vec::new();
        for name in frontier {
            if !visited.insert(name.clone()) {
                continue;
            }
            for p in by_targetname.get(&name).into_iter().flatten() {
                let cls_l = p.classname.trim().to_ascii_lowercase();
                if MOVING_BRUSH_CLASSES.contains(&cls_l.as_str()) {
                    return Some(cls_l);
                }
                if let Some(gp) = prop_ci(p, "parentname").map(str::trim)
                    && !gp.is_empty()
                {
                    next.push(gp.to_ascii_lowercase());
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    None
}

fn check_color_correction_volume_portal(map: &Map, findings: &mut Vec<CheckFinding>) {
    let has_portal_or_commander = map.entities.iter().any(|e| {
        is_class(e, "trigger_portal")
            || is_class(e, "emp_imp_commander")
            || is_class(e, "emp_nf_commander")
    });
    if !has_portal_or_commander {
        return;
    }

    let ids: Vec<String> = map
        .entities
        .iter()
        .filter(|e| is_class(e, "color_correction_volume"))
        .map(|e| e.id.clone())
        .collect();
    if ids.is_empty() {
        return;
    }
    let n = ids.len();
    push_empires_finding(
        findings,
        "color_correction_volume_portal_trap",
        Severity::Warning,
        format!(
            "{n} `color_correction_volume` entity/entities found alongside `trigger_portal` or Commander entities — brush volumes miss instant portal teleports and Commander overhead RTS view; use point `color_correction` with falloff radius instead."
        ),
        format!(
            "{n} `color_correction_volume`-Entität(en) zusammen mit `trigger_portal` oder Commander-Entitäten gefunden — Brush-Volumen verfehlen Portal-Teleports und die Commander-RTS-Ansicht; stattdessen Punkt-`color_correction` mit Falloff-Radius nutzen."
        ),
        ids,
        None,
    );
}

fn check_water_analog_cheap_and_nodraw(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (mut ids, mut seen, mut reasons) = (Vec::new(), BTreeSet::new(), Vec::new());

    for ent in &map.entities {
        if !is_class(ent, "func_water_analog") {
            continue;
        }
        let bad_non_top = ent.blocks.iter().any(|blk| {
            blk.faces.iter().any(|face| {
                face.plane.normal.normalize_or_zero().z <= WATER_ANALOG_TOP_MIN_NZ
                    && !face.material.trim().eq_ignore_ascii_case(TOOL_NODRAW)
            })
        });
        if bad_non_top && seen.insert(ent.id.clone()) {
            ids.push(ent.id.clone());
            if reasons.len() < 4 {
                reasons.push(format!("`{}` non-top face not TOOLS/TOOLSNODRAW", ent.id));
            }
        }
    }

    let water_lods: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| is_class(e, "water_lod_control"))
        .collect();
    let has_water_lod_io = !water_lods.is_empty()
        && map.entities.iter().any(|src| {
            src.connections.iter().any(|conn| {
                let inp = conn.input.trim();
                (inp.eq_ignore_ascii_case("SetCheapWaterStartDistance")
                    || inp.eq_ignore_ascii_case("SetCheapWaterEndDistance"))
                    && water_lods
                        .iter()
                        .any(|cand| connection_targets_entity(src, conn, cand))
            })
        });

    if has_water_lod_io {
        for blk in map
            .blocks
            .iter()
            .chain(map.entities.iter().flat_map(|e| &e.blocks))
        {
            let non_cheap_mat = blk
                .faces
                .iter()
                .find(|f| {
                    is_water_material(&f.material) && !is_safe_cheap_water_material(&f.material)
                })
                .map(|f| f.material.trim());
            if let Some(mat) = non_cheap_mat
                && seen.insert(blk.id.clone())
            {
                ids.push(blk.id.clone());
                if reasons.len() < 4 {
                    reasons.push(format!(
                        "`{}` uses non-cheap water `{mat}` with water_lod_control I/O",
                        blk.id
                    ));
                }
            }
        }
    }

    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), reasons.join(", "));
    push_empires_finding(
        findings,
        "water_analog_cheap_and_nodraw_trap",
        Severity::Warning,
        format!(
            "{n} water analog / `water_lod_control` issue(s): ensure all non-top `func_water_analog` faces use `TOOLS/TOOLSNODRAW` and water faces use cheap/flood/custom materials when driving `water_lod_control` I/O: {detail}."
        ),
        format!(
            "{n} `func_water_analog`- / `water_lod_control`-Problem(e): alle nicht-oberen `func_water_analog`-Flächen müssen `TOOLS/TOOLSNODRAW` nutzen und Wasserflächen bei `water_lod_control`-I/O günstige (`cheap`/`flood`/`custom/`) Materialien verwenden: {detail}."
        ),
        ids,
        None,
    );
}

fn check_research_listener_brittle_name(map: &Map, findings: &mut Vec<CheckFinding>) {
    let (mut ids, mut samples) = (Vec::new(), Vec::new());
    for ent in &map.entities {
        if !is_class(ent, "emp_logic_research_listener") {
            continue;
        }
        if let Some(name) = prop_ci(ent, "ResearchName").map(str::trim)
            && !name.is_empty()
            && !name.eq_ignore_ascii_case("All")
        {
            ids.push(ent.id.clone());
            if samples.len() < 4 {
                samples.push(format!("`{}` (`{name}`)", ent.id));
            }
        }
    }
    if ids.is_empty() {
        return;
    }
    let (n, detail) = (ids.len(), samples.join(", "));
    push_empires_finding(
        findings,
        "research_listener_brittle_name_trap",
        Severity::Info,
        format!(
            "{n} `emp_logic_research_listener` entity/entities filter on a specific `ResearchName` other than `All` — verify exact research script names across Empires updates or use `All` + `math_counter` milestones: {detail}."
        ),
        format!(
            "{n} `emp_logic_research_listener`-Entität(en) filtern auf einen spezifischen `ResearchName` statt `All` — exakte Forschungs-Skriptnamen über Empires-Updates hinweg prüfen oder `All` + `math_counter`-Meilensteine nutzen: {detail}."
        ),
        ids,
        None,
    );
}

fn collect_bad_io_sources<F: Fn(&str) -> bool>(
    map: &Map,
    target_class: &str,
    input_name: &str,
    param_matches: F,
) -> (Vec<String>, Vec<String>) {
    let targets: Vec<&Entity> = map
        .entities
        .iter()
        .filter(|e| e.classname.trim().eq_ignore_ascii_case(target_class))
        .collect();
    if targets.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let (mut ids, mut seen, mut samples) = (Vec::new(), BTreeSet::new(), Vec::new());
    for src in &map.entities {
        for conn in &src.connections {
            if !conn.input.trim().eq_ignore_ascii_case(input_name)
                || !param_matches(&conn.parameter)
            {
                continue;
            }
            if targets
                .iter()
                .any(|cand| connection_targets_entity(src, conn, cand))
            {
                if seen.insert(src.id.clone()) {
                    ids.push(src.id.clone());
                }
                if samples.len() < 4 {
                    let p = conn.parameter.trim();
                    let label = if p.is_empty() {
                        format!("`{}` -> `{}`.{input_name}", src.id, conn.target)
                    } else {
                        format!("`{}` -> `{}`.{input_name}(`{p}`)", src.id, conn.target)
                    };
                    samples.push(label);
                }
            }
        }
    }
    (ids, samples)
}

fn is_class(ent: &Entity, expected: &str) -> bool {
    ent.classname.trim().eq_ignore_ascii_case(expected)
}

fn is_safe_cheap_water_material(material: &str) -> bool {
    let norm = material.trim().replace('\\', "/").to_ascii_lowercase();
    norm.contains("cheap") || norm.contains("flood") || norm.contains("custom/")
}

fn connection_targets_entity(source: &Entity, conn: &IoConnection, candidate: &Entity) -> bool {
    let pat = conn.target.trim().to_ascii_lowercase();
    if pat.is_empty() {
        return false;
    }
    if pat == "!self" {
        return source.id == candidate.id;
    }
    if let Some(tn) = prop_ci(candidate, "targetname").map(str::trim)
        && !tn.is_empty()
        && target_matches_wildcard(&pat, &tn.to_ascii_lowercase())
    {
        return true;
    }
    let cls_l = candidate.classname.trim().to_ascii_lowercase();
    !cls_l.is_empty() && target_matches_wildcard(&pat, &cls_l)
}

fn target_matches_wildcard(pat_lc: &str, name_lc: &str) -> bool {
    if let Some(prefix) = pat_lc.strip_suffix('*') {
        name_lc.starts_with(prefix)
    } else {
        name_lc == pat_lc
    }
}
