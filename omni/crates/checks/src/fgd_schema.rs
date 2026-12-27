//! FGD schema validation (unknown keys, I/O inputs/outputs) and 64p `light_dynamic` guardian.

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{CheckContext, Entity, FgdClassSchema, Map};

use crate::empires::prop_ci;
use crate::model::{CheckCategory, CheckFinding, Severity};

const MAX_SAMPLES: usize = 4;

const UNIVERSAL_ENGINE_KEYS: &[&str] = &[
    "classname",
    "id",
    "hammerid",
    "origin",
    "angles",
    "targetname",
    "parentname",
    "spawnflags",
    "model",
    "skin",
    "body",
    "solid",
    "rendermode",
    "renderamt",
    "rendercolor",
    "renderfx",
    "disableshadows",
    "disablereceiveshadows",
    "disableselfshadowing",
    "ignorenormals",
    "fademindist",
    "fademaxdist",
    "fadescale",
    "mindxlevel",
    "maxdxlevel",
    "mincpulevel",
    "maxcpulevel",
    "mingpulevel",
    "maxgpulevel",
    "vscripts",
    "thinkfunction",
    "responsecontext",
    "globalname",
    "shadowcastdist",
    "drawinfastreflection",
    "lightingorigin",
    "screenspacefade",
    "startdisabled",
    "lightmapscale",
    "sides",
    "basisorigin",
    "basisnormal",
    "basisu",
    "basisv",
    "uv0",
    "uv1",
    "uv2",
    "uv3",
    "startu",
    "endu",
    "startv",
    "endv",
    "disableflashlight",
    "enableflashlight",
    "disablevertexlighting",
    "disablex360",
    "renderinfastreflection",
    "generatelightmaps",
    "disableambientocclusion",
    "vrad_model_cast_shadows",
    "_light_radius",
    "sunspreadangle",
    "comments",
    "editor_color",
];

const WORLDSPAWN_ENGINE_KEYS: &[&str] = &[
    "mapversion",
    "skyname",
    "message",
    "detailmaterial",
    "detailvbsp",
    "maxpropscreenwidth",
    "minpropscreenwidth",
    "coldworld",
    "chaptertitle",
    "startdark",
    "gametitle",
    "newunit",
    "maxoccludeearea",
    "minoccluderarea",
    "maxoccludeearea_x360",
    "minoccluderarea_x360",
    "comment",
];

/// Inputs that the game answers although its FGD does not list them (class, inputs).
const INPUTS_MISSING_IN_FGD: &[(&str, &[&str])] =
    &[("env_fog_controller", &["setmaxdensity", "setradial"])];

const UNIVERSAL_ENTITY_INPUTS: &[&str] = &[
    "kill",
    "killhierarchy",
    "addoutput",
    "fireuser1",
    "fireuser2",
    "fireuser3",
    "fireuser4",
    "setparent",
    "clearparent",
    "setparentattachment",
    "setparentattachmentmaintainoffset",
    "use",
    "alpha",
    "color",
    "setdamagefilter",
    "dispatchresponse",
    "runscriptcode",
    "runscriptfile",
    "callscriptfunction",
    "alternativeicon",
    "addcontext",
    "removecontext",
    "clearcontext",
    "setteam",
    "ignite",
    "ignitelifetime",
    "becomeragdoll",
    "disabledraw",
    "enabledraw",
    "setbodygroup",
    "skin",
];

const UNIVERSAL_ENTITY_OUTPUTS: &[&str] = &["onuser1", "onuser2", "onuser3", "onuser4", "onkilled"];

#[derive(Default)]
struct IssueCollector {
    ids: Vec<String>,
    seen_ids: BTreeSet<String>,
    samples: Vec<String>,
    count: usize,
}

impl IssueCollector {
    fn record(&mut self, id: &str, sample: String) {
        self.count += 1;
        if self.seen_ids.insert(id.to_owned()) {
            self.ids.push(id.to_owned());
        }
        if self.samples.len() < MAX_SAMPLES && !self.samples.contains(&sample) {
            self.samples.push(sample);
        }
    }

    fn format_samples(&self) -> String {
        self.samples.join(", ")
    }
}

/// Checks `light_dynamic` usage (always) and validates entity keys & I/O against `ctx.fgd_schemas`.
pub(crate) fn check_fgd_schema_and_dynamic_lights(
    map: &Map,
    ctx: &CheckContext,
    findings: &mut Vec<CheckFinding>,
) {
    check_dynamic_lights_64p(map, findings);
    if ctx.fgd_schemas.is_empty() {
        return;
    }
    check_unknown_keys(map, ctx, findings);
    check_unknown_inputs(map, ctx, findings);
    check_unknown_outputs(map, ctx, findings);
}

fn check_dynamic_lights_64p(map: &Map, findings: &mut Vec<CheckFinding>) {
    let ids: Vec<String> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("light_dynamic"))
        .map(|e| e.id.clone())
        .collect();
    if ids.is_empty() {
        return;
    }
    let count = ids.len();
    findings.push(CheckFinding {
        code: "dynamic_light_64p".to_owned(),
        category: CheckCategory::EdictsAndVehicles,
        severity: Severity::Warning,
        message_en: format!(
            "{count} light_dynamic entit{} found — dynamic lights hurt 64p Empires FPS and spend runtime edicts; convert to light_spot + env_sprite (requires confirmation).",
            if count == 1 { "y" } else { "ies" }
        ),
        message_de: format!(
            "{count} light_dynamic-Entität{} gefunden — dynamische Lichter senken die 64p-Empires-FPS und belegen Edicts; in light_spot + env_sprite umwandeln (Bestätigung nötig).",
            if count == 1 { "" } else { "en" }
        ),
        target_ids: ids,
        fix: None,
    });
}

fn is_universal_key(key_lc: &str) -> bool {
    UNIVERSAL_ENGINE_KEYS.contains(&key_lc) || key_lc.starts_with("_omni_")
}

/// Keys that the game reads although its FGD does not list them.
fn is_known_to_the_game(class_lc: &str, key_lc: &str) -> bool {
    matches!((class_lc, key_lc), ("sky_camera", "fogmaxdensity"))
}

fn is_allowed_worldspawn_key(key_lc: &str) -> bool {
    is_universal_key(key_lc) || WORLDSPAWN_ENGINE_KEYS.contains(&key_lc)
}

fn check_unknown_keys(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    let mut issues = IssueCollector::default();

    if let Some(ws_schema) = ctx.fgd_schemas.get("worldspawn")
        && !ws_schema.properties.is_empty()
    {
        for key in map.world_properties.keys() {
            let key_lc = key.to_ascii_lowercase();
            if !ws_schema.properties.contains(&key_lc) && !is_allowed_worldspawn_key(&key_lc) {
                issues.record("worldspawn", format!("worldspawn.{key}"));
            }
        }
    }

    for ent in &map.entities {
        let class_lc = ent.classname.to_ascii_lowercase();
        let Some(schema) = ctx.fgd_schemas.get(&class_lc) else {
            continue;
        };
        if schema.properties.is_empty() {
            continue;
        }
        let is_brush = !ent.blocks.is_empty() || schema.is_solid;
        for key in ent.properties.keys() {
            let key_lc = key.to_ascii_lowercase();
            let brush_minlight = is_brush && key_lc == "_minlight";
            let known = is_universal_key(&key_lc) || is_known_to_the_game(&class_lc, &key_lc);
            if !schema.properties.contains(&key_lc) && !known && !brush_minlight {
                issues.record(&ent.id, format!("{class_lc}.{key}"));
            }
        }
    }

    if issues.count == 0 {
        return;
    }
    let samples = issues.format_samples();
    let entity_count = issues.ids.len();
    findings.push(CheckFinding {
        code: "fgd_unknown_key".to_owned(),
        category: CheckCategory::EmpiresRules,
        severity: Severity::Warning,
        message_en: format!(
            "{} unknown FGD key(s) across {entity_count} entit{}: {samples}.",
            issues.count,
            if entity_count == 1 { "y" } else { "ies" }
        ),
        message_de: format!(
            "{} unbekannte(r) FGD-Key(s) bei {entity_count} Entität{}: {samples}.",
            issues.count,
            if entity_count == 1 { "" } else { "en" }
        ),
        target_ids: issues.ids,
        fix: None,
    });
}

fn check_unknown_inputs(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    let mut targets_by_name: BTreeMap<String, Vec<&Entity>> = BTreeMap::new();
    for ent in &map.entities {
        if let Some(name) = prop_ci(ent, "targetname")
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            targets_by_name
                .entry(name.to_ascii_lowercase())
                .or_default()
                .push(ent);
        }
    }

    let mut issues = IssueCollector::default();
    for ent in &map.entities {
        for conn in &ent.connections {
            let target = conn.target.trim();
            if target.is_empty() || target.starts_with('!') || target.contains('*') {
                continue;
            }
            let Some(targets) = targets_by_name.get(&target.to_ascii_lowercase()) else {
                continue;
            };

            let mut schemas: Vec<&FgdClassSchema> = Vec::with_capacity(targets.len());
            let mut classes = BTreeSet::new();
            let mut all_have_schema = true;
            for tgt in targets {
                let class_lc = tgt.classname.to_ascii_lowercase();
                match ctx.fgd_schemas.get(&class_lc) {
                    Some(schema) if !schema.inputs.is_empty() => {
                        schemas.push(schema);
                        classes.insert(class_lc);
                    }
                    _ => {
                        all_have_schema = false;
                        break;
                    }
                }
            }
            if !all_have_schema || schemas.is_empty() {
                continue;
            }

            let input_trimmed = conn.input.trim();
            let input_lc = input_trimmed.to_ascii_lowercase();
            if UNIVERSAL_ENTITY_INPUTS.contains(&input_lc.as_str())
                || schemas.iter().any(|s| s.inputs.contains(&input_lc))
                || INPUTS_MISSING_IN_FGD.iter().any(|(class, inputs)| {
                    classes.contains(*class) && inputs.contains(&input_lc.as_str())
                })
            {
                continue;
            }

            let class_label = classes.into_iter().collect::<Vec<_>>().join("/");
            issues.record(&ent.id, format!("{target}:{input_trimmed} ({class_label})"));
        }
    }

    if issues.count == 0 {
        return;
    }
    let samples = issues.format_samples();
    let entity_count = issues.ids.len();
    findings.push(CheckFinding {
        code: "fgd_unknown_input".to_owned(),
        category: CheckCategory::EmpiresRules,
        severity: Severity::Warning,
        message_en: format!(
            "{} I/O connection(s) across {entity_count} source entit{} target an unknown FGD input: {samples}.",
            issues.count,
            if entity_count == 1 { "y" } else { "ies" }
        ),
        message_de: format!(
            "{} I/O-Verbindung(en) bei {entity_count} Quell-Entität{} rufen einen unbekannten FGD-Input auf: {samples}.",
            issues.count,
            if entity_count == 1 { "" } else { "en" }
        ),
        target_ids: issues.ids,
        fix: None,
    });
}

fn check_unknown_outputs(map: &Map, ctx: &CheckContext, findings: &mut Vec<CheckFinding>) {
    let mut issues = IssueCollector::default();
    for ent in &map.entities {
        let class_lc = ent.classname.to_ascii_lowercase();
        let Some(schema) = ctx.fgd_schemas.get(&class_lc) else {
            continue;
        };
        if schema.outputs.is_empty() {
            continue;
        }
        for conn in &ent.connections {
            let output_trimmed = conn.output.trim();
            let output_lc = output_trimmed.to_ascii_lowercase();
            if UNIVERSAL_ENTITY_OUTPUTS.contains(&output_lc.as_str())
                || schema.outputs.contains(&output_lc)
            {
                continue;
            }
            issues.record(&ent.id, format!("{class_lc}.{output_trimmed}"));
        }
    }

    if issues.count == 0 {
        return;
    }
    let samples = issues.format_samples();
    let entity_count = issues.ids.len();
    findings.push(CheckFinding {
        code: "fgd_unknown_output".to_owned(),
        category: CheckCategory::EmpiresRules,
        severity: Severity::Warning,
        message_en: format!(
            "{} unknown FGD output(s) across {entity_count} entit{}: {samples}.",
            issues.count,
            if entity_count == 1 { "y" } else { "ies" }
        ),
        message_de: format!(
            "{} unbekannte(r) FGD-Output(s) bei {entity_count} Entität{}: {samples}.",
            issues.count,
            if entity_count == 1 { "" } else { "en" }
        ),
        target_ids: issues.ids,
        fix: None,
    });
}
