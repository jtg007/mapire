//! Pure-domain 1-Click BSP-Rescue analyzer & deterministic map sanitizer (`Paket 7.3`).
//!
//! Detects & repairs all 7 Empires / Source Engine decompile & Hard Rule defects:
//! 1. Power-4 displacements (`17x17 -> 9x9` even-sample downgrade)
//! 2. Banned `prop_static` models (`lighttree04*`, `palms/palm01..04`, etc.)
//! 3. `rockcliff_cluster*` `$ssbump` skin 0 -> safe skin 2
//! 4. Micro-brushes (`min_extent < 1.0 HU` or volume `< 8.0 HU^3`, skipping displacements)
//!    and degenerate faces (`< 3` vertices)
//! 5. `env_fog_controller` Hard Rule (`fogenable=1`, `spawnflags=1`, `farz >= 49152`)
//! 6. `sky_camera` 1:1 undivided fog parity (catches `/ 16` division bug)
//! 7. Stuck or sunken team spawns lifted `+8.0 HU` above the 3D BVH floor

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::bsp_rescue_checks::{
    SPAWN_LIFT_HU, apply_safe_fog_controller, check_fog_controller, check_sky_camera_fog,
    compute_safe_farz_hu, find_stuck_or_sunk_spawns, prop_ci, set_prop_ci, sync_sky_cameras,
    unstick_map_spawns,
};
use crate::csg::block_has_displacement;
use crate::disp_qhull::downgrade_power4_blocks_to_3;
use crate::empires_rules::{
    PhyModelHulls, ROCKCLIFF_LOOKALIKE_SKIN, check_banned_static_prop,
    healthy_twin_of_banned_model, is_rockcliff_cluster_skin0,
};
use crate::model::{Block, Map};

const MICRO_MIN_VOLUME_HU3: f64 = 8.0;
const MICRO_MAX_AXIS_HU: f64 = 8.0;
const MICRO_TINY_AXIS_HU: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BspRescueSeverity {
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BspRescueFinding {
    pub code: String,
    pub severity: BspRescueSeverity,
    pub count: usize,
    pub title_de: String,
    pub title_en: String,
    pub detail_de: String,
    pub detail_en: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct BspRescueOptions {
    pub downsample_power4: bool,
    pub fix_banned_props: bool,
    pub fix_rockcliff_skin0: bool,
    pub prune_micro_brushes: bool,
    pub fix_fog_farz: bool,
    pub sync_sky_camera_fog: bool,
    pub unstick_spawns: bool,
}

impl BspRescueOptions {
    /// Repairs nothing but what the finding `code` is about.
    pub fn only(code: &str) -> Self {
        Self {
            downsample_power4: code == "power4_displacements",
            fix_banned_props: code == "banned_props",
            fix_rockcliff_skin0: code == "rockcliff_skin0",
            prune_micro_brushes: matches!(code, "micro_brushes" | "degenerate_faces"),
            fix_fog_farz: code == "unsafe_farz",
            sync_sky_camera_fog: code == "sky_camera_fog_mismatch",
            unstick_spawns: code == "stuck_spawns",
        }
    }
}

impl Default for BspRescueOptions {
    fn default() -> Self {
        Self {
            downsample_power4: true,
            fix_banned_props: true,
            fix_rockcliff_skin0: true,
            prune_micro_brushes: true,
            fix_fog_farz: true,
            sync_sky_camera_fog: true,
            unstick_spawns: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BspRescueReport {
    pub findings: Vec<BspRescueFinding>,
    pub power4_count: usize,
    pub banned_prop_ids: Vec<String>,
    pub rockcliff_skin0_ids: Vec<String>,
    pub micro_brush_ids: Vec<String>,
    pub degenerate_face_count: usize,
    pub needs_farz_fix: bool,
    pub recommended_farz_hu: i32,
    pub needs_sky_camera_sync: bool,
    pub stuck_spawn_ids: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BspRescueResult {
    pub applied: bool,
    pub power4_downsampled: usize,
    /// Banned props that now show their healthy twin at the same place.
    #[serde(default)]
    pub banned_props_replaced: usize,
    pub banned_props_removed: usize,
    pub rockcliff_skin0_fixed: usize,
    pub micro_brushes_pruned: usize,
    #[serde(default)]
    pub degenerate_faces_cleaned: usize,
    pub farz_set_hu: Option<i32>,
    pub sky_camera_fog_synced: bool,
    pub spawns_unstuck: usize,
    pub summary_parts: Vec<String>,
}

/// Analyzes `map` for all 7 Empires / Source Engine BSP-Rescue defect classes.
pub fn analyze_bsp_rescue(
    map: &Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
) -> BspRescueReport {
    let mut findings = Vec::new();
    let power4_count = count_power4(map);
    if power4_count > 0 {
        push_finding(
            &mut findings,
            "power4_displacements",
            BspRescueSeverity::Error,
            power4_count,
            format!("{power4_count} Power-4-Displacement(s)"),
            format!("{power4_count} Power-4 displacement(s)"),
            format!("{power4_count} Power-4 (17x17) auf Power-3 (9x9) reduzieren."),
            format!("Downsample {power4_count} Power-4 (17x17) displacement(s) to Power-3 (9x9)."),
        );
    }

    let (banned_prop_ids, rockcliff_skin0_ids) = scan_static_props(map);
    if !banned_prop_ids.is_empty() {
        let n = banned_prop_ids.len();
        push_finding(
            &mut findings,
            "banned_props",
            BspRescueSeverity::Error,
            n,
            format!("{n} gesperrte(s) Prop(s)"),
            format!("{n} banned prop(s)"),
            format!(
                "{n} gesperrte(s) Empires-prop_static durch ein ähnliches Modell ersetzen oder entfernen."
            ),
            format!("Replace {n} banned Empires prop_static with a similar model or remove them."),
        );
    }
    if !rockcliff_skin0_ids.is_empty() {
        let n = rockcliff_skin0_ids.len();
        push_finding(
            &mut findings,
            "rockcliff_skin0",
            BspRescueSeverity::Warning,
            n,
            format!("{n} Rockcliff Skin 0"),
            format!("{n} rockcliff skin 0"),
            format!("{n} rockcliff_cluster*-Prop(s) auf Skin {ROCKCLIFF_LOOKALIKE_SKIN} setzen."),
            format!(
                "Switch {n} rockcliff_cluster* prop(s) from skin 0 to skin {ROCKCLIFF_LOOKALIKE_SKIN}."
            ),
        );
    }

    let (micro_brush_ids, degenerate_face_count) = scan_micro_and_degenerate(map);
    if !micro_brush_ids.is_empty() {
        let n = micro_brush_ids.len();
        push_finding(
            &mut findings,
            "micro_brushes",
            BspRescueSeverity::Warning,
            n,
            format!("{n} Mikro-Brush(es)"),
            format!("{n} micro-brush(es)"),
            format!("{n} Mikro-/degenerierte Brush(es) (< 1 HU / < 8 HU^3) entfernen."),
            format!("Prune {n} micro/degenerate brush(es) (< 1 HU or < 8 HU^3)."),
        );
    }
    if degenerate_face_count > 0 {
        push_finding(
            &mut findings,
            "degenerate_faces",
            BspRescueSeverity::Warning,
            degenerate_face_count,
            format!("{degenerate_face_count} degenerierte Fläche(n)"),
            format!("{degenerate_face_count} degenerate face(s)"),
            format!("{degenerate_face_count} Fläche(n) mit < 3 Vertices bereinigen."),
            format!("Clean up {degenerate_face_count} degenerate face(s) (< 3 vertices)."),
        );
    }

    let recommended_farz_hu = compute_safe_farz_hu(map);
    let (needs_farz_fix, fog_de, fog_en) = check_fog_controller(map, recommended_farz_hu);
    if needs_farz_fix {
        push_finding(
            &mut findings,
            "unsafe_farz",
            BspRescueSeverity::Error,
            1,
            "Unsicheres env_fog_controller".to_owned(),
            "Unsafe env_fog_controller".to_owned(),
            fog_de,
            fog_en,
        );
    }

    let (needs_sky_camera_sync, div16, sky_de, sky_en) = check_sky_camera_fog(map, needs_farz_fix);
    if needs_sky_camera_sync {
        let sev = if div16 {
            BspRescueSeverity::Error
        } else {
            BspRescueSeverity::Warning
        };
        push_finding(
            &mut findings,
            "sky_camera_fog_mismatch",
            sev,
            1,
            "sky_camera 1:1 Nebel".to_owned(),
            "sky_camera 1:1 fog".to_owned(),
            sky_de,
            sky_en,
        );
    }

    let stuck_spawn_ids = find_stuck_or_sunk_spawns(map, phy_hulls);
    if !stuck_spawn_ids.is_empty() {
        let n = stuck_spawn_ids.len();
        push_finding(
            &mut findings,
            "stuck_spawns",
            BspRescueSeverity::Error,
            n,
            format!("{n} blockierte(r) Spawn(s)"),
            format!("{n} stuck spawn(s)"),
            format!("{n} Spawn(s) +{SPAWN_LIFT_HU:.0} HU über dem Boden platzieren."),
            format!("Lift {n} stuck/sunken spawn(s) to +{SPAWN_LIFT_HU:.0} HU above BVH floor."),
        );
    }

    BspRescueReport {
        findings,
        power4_count,
        banned_prop_ids,
        rockcliff_skin0_ids,
        micro_brush_ids,
        degenerate_face_count,
        needs_farz_fix,
        recommended_farz_hu,
        needs_sky_camera_sync,
        stuck_spawn_ids,
    }
}

/// Applies every enabled BSP-Rescue repair deterministically onto `map`.
pub fn apply_bsp_rescue_to_map(
    map: &mut Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
    opts: &BspRescueOptions,
) -> BspRescueResult {
    apply_bsp_rescue_with_spawn_origins(map, phy_hulls, opts, None)
}

/// Applies every enabled BSP-Rescue repair, optionally reusing off-lock precomputed spawn origins
/// (`entity_id -> "x y z"`) to skip rebuilding `PlaytestWorld` under lock.
pub fn apply_bsp_rescue_with_spawn_origins(
    map: &mut Map,
    phy_hulls: &BTreeMap<String, PhyModelHulls>,
    opts: &BspRescueOptions,
    precomputed_spawn_origins: Option<&BTreeMap<String, String>>,
) -> BspRescueResult {
    let mut parts = Vec::new();
    let (mut power4_downsampled, mut banned_props_removed) = (0usize, 0usize);
    let mut banned_props_replaced = 0usize;
    let (mut rockcliff_skin0_fixed, mut micro_brushes_pruned, mut degenerate_faces_cleaned) =
        (0usize, 0usize, 0usize);
    let (mut farz_set_hu, mut sky_camera_fog_synced) = (None, false);

    if opts.downsample_power4 {
        power4_downsampled += downgrade_power4_blocks_to_3(&mut map.blocks, &[]).len();
        for ent in &mut map.entities {
            power4_downsampled += downgrade_power4_blocks_to_3(&mut ent.blocks, &[]).len();
        }
        if power4_downsampled > 0 {
            parts.push(format!("Power-4->3 ({power4_downsampled})"));
        }
    }

    if opts.fix_banned_props || opts.fix_rockcliff_skin0 {
        let (banned_ids, rock_ids) = scan_static_props(map);
        if opts.fix_banned_props && !banned_ids.is_empty() {
            let banned: BTreeSet<&str> = banned_ids.iter().map(String::as_str).collect();
            for ent in &mut map.entities {
                if banned.contains(ent.id.as_str())
                    && let Some(twin) =
                        prop_ci(&ent.properties, "model").and_then(healthy_twin_of_banned_model)
                {
                    set_prop_ci(&mut ent.properties, "model", &twin);
                    banned_props_replaced += 1;
                }
            }
            if banned_props_replaced > 0 {
                parts.push(format!("Replaced banned props ({banned_props_replaced})"));
            }
            let banned: BTreeSet<String> = scan_static_props(map).0.into_iter().collect();
            let before = map.entities.len();
            map.entities.retain(|e| !banned.contains(&e.id));
            banned_props_removed = before - map.entities.len();
            if banned_props_removed > 0 {
                parts.push(format!("Removed banned props ({banned_props_removed})"));
            }
        }
        if opts.fix_rockcliff_skin0 && !rock_ids.is_empty() {
            let rock: BTreeSet<&str> = rock_ids.iter().map(String::as_str).collect();
            let skin = ROCKCLIFF_LOOKALIKE_SKIN.to_string();
            for ent in map
                .entities
                .iter_mut()
                .filter(|e| rock.contains(e.id.as_str()))
            {
                set_prop_ci(&mut ent.properties, "skin", &skin);
                rockcliff_skin0_fixed += 1;
            }
            if rockcliff_skin0_fixed > 0 {
                parts.push(format!(
                    "rockcliff skin 0->{skin} ({rockcliff_skin0_fixed})"
                ));
            }
        }
    }

    if opts.prune_micro_brushes {
        micro_brushes_pruned += prune_blocks(&mut map.blocks, &mut degenerate_faces_cleaned);
        let mut kept = Vec::with_capacity(map.entities.len());
        for mut ent in std::mem::take(&mut map.entities) {
            let was_brush = ent.is_brush_entity();
            if was_brush {
                micro_brushes_pruned +=
                    prune_blocks(&mut ent.blocks, &mut degenerate_faces_cleaned);
            }
            if !was_brush || !ent.blocks.is_empty() {
                kept.push(ent);
            }
        }
        map.entities = kept;
        if micro_brushes_pruned > 0 {
            parts.push(format!("Pruned micro-brushes ({micro_brushes_pruned})"));
        }
        if degenerate_faces_cleaned > 0 {
            parts.push(format!(
                "Cleaned degenerate faces ({degenerate_faces_cleaned})"
            ));
        }
    }

    if opts.fix_fog_farz {
        let rec_farz = compute_safe_farz_hu(map);
        if check_fog_controller(map, rec_farz).0 {
            let applied = apply_safe_fog_controller(map, rec_farz);
            farz_set_hu = Some(applied);
            parts.push(format!("farz={applied} HU (Master)"));
        }
    }
    if opts.sync_sky_camera_fog && check_sky_camera_fog(map, false).0 && sync_sky_cameras(map) > 0 {
        sky_camera_fog_synced = true;
        parts.push("sky_camera 1:1 fog sync".to_owned());
    }
    let spawns_unstuck = if opts.unstick_spawns {
        match precomputed_spawn_origins {
            Some(origins) => {
                let mut count = 0usize;
                for ent in &mut map.entities {
                    let Some(new_origin) = origins.get(&ent.id) else {
                        continue;
                    };
                    let trimmed = new_origin.trim();
                    if prop_ci(&ent.properties, "origin") != Some(trimmed) {
                        set_prop_ci(&mut ent.properties, "origin", trimmed);
                        count += 1;
                    }
                }
                count
            }
            None => unstick_map_spawns(map, phy_hulls),
        }
    } else {
        0
    };
    if spawns_unstuck > 0 {
        parts.push(format!("Unstuck spawns ({spawns_unstuck})"));
    }

    BspRescueResult {
        applied: !parts.is_empty(),
        power4_downsampled,
        banned_props_replaced,
        banned_props_removed,
        rockcliff_skin0_fixed,
        micro_brushes_pruned,
        degenerate_faces_cleaned,
        farz_set_hu,
        sky_camera_fog_synced,
        spawns_unstuck,
        summary_parts: parts,
    }
}

#[allow(clippy::too_many_arguments)]
fn push_finding(
    out: &mut Vec<BspRescueFinding>,
    code: &str,
    severity: BspRescueSeverity,
    count: usize,
    title_de: String,
    title_en: String,
    detail_de: String,
    detail_en: String,
) {
    out.push(BspRescueFinding {
        code: code.to_owned(),
        severity,
        count,
        title_de,
        title_en,
        detail_de,
        detail_en,
    });
}

fn count_power4(map: &Map) -> usize {
    let cb = |blks: &[Block]| {
        blks.iter()
            .flat_map(|b| &b.faces)
            .filter(|f| f.displacement.as_ref().is_some_and(|d| d.power == 4))
            .count()
    };
    cb(&map.blocks) + map.entities.iter().map(|e| cb(&e.blocks)).sum::<usize>()
}

fn scan_static_props(map: &Map) -> (Vec<String>, Vec<String>) {
    let (mut banned, mut rock) = (Vec::new(), Vec::new());
    for ent in &map.entities {
        if !ent.classname.trim().eq_ignore_ascii_case("prop_static") {
            continue;
        }
        let Some(model) = prop_ci(&ent.properties, "model") else {
            continue;
        };
        let skin = prop_ci(&ent.properties, "skin")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
        if check_banned_static_prop(model, ROCKCLIFF_LOOKALIKE_SKIN).is_some() {
            banned.push(ent.id.clone());
        } else if is_rockcliff_cluster_skin0(model, skin) {
            rock.push(ent.id.clone());
        } else if check_banned_static_prop(model, skin).is_some() {
            banned.push(ent.id.clone());
        }
    }
    (banned, rock)
}

fn scan_micro_and_degenerate(map: &Map) -> (Vec<String>, usize) {
    let (mut micro, mut degen) = (Vec::new(), 0usize);
    let mut scan = |blks: &[Block]| {
        for blk in blks.iter().filter(|b| !block_has_displacement(b)) {
            let (is_m, d) = inspect_block(blk);
            if is_m {
                micro.push(blk.id.clone());
            }
            degen += d;
        }
    };
    scan(&map.blocks);
    for ent in &map.entities {
        scan(&ent.blocks);
    }
    (micro, degen)
}

fn inspect_block(blk: &Block) -> (bool, usize) {
    match blk.reconstruct() {
        Ok(rec) => {
            let sz = rec.bounds.size();
            let max_ext = sz.x.max(sz.y).max(sz.z);
            let all_tiny =
                sz.x < MICRO_TINY_AXIS_HU && sz.y < MICRO_TINY_AXIS_HU && sz.z < MICRO_TINY_AXIS_HU;
            let micro = !rec.volume.is_finite()
                || rec.volume <= 1e-6
                || !max_ext.is_finite()
                || all_tiny
                || (rec.volume < MICRO_MIN_VOLUME_HU3 && max_ext < MICRO_MAX_AXIS_HU);
            let degen = blk.faces.len().saturating_sub(rec.faces.len())
                + rec.faces.iter().filter(|f| f.vertices.len() < 3).count();
            (micro, degen)
        }
        Err(_) => (true, blk.faces.len().max(1)),
    }
}

fn prune_blocks(blocks: &mut Vec<Block>, faces_cleaned: &mut usize) -> usize {
    let mut removed = 0usize;
    let mut kept = Vec::with_capacity(blocks.len());
    for mut blk in std::mem::take(blocks) {
        if block_has_displacement(&blk) {
            kept.push(blk);
            continue;
        }
        let (is_micro, degen) = inspect_block(&blk);
        if is_micro {
            removed += 1;
            continue;
        }
        if degen > 0
            && let Ok(rec) = blk.reconstruct()
        {
            let alive: BTreeSet<usize> = rec
                .faces
                .iter()
                .filter(|f| f.vertices.len() >= 3)
                .map(|f| f.face_index)
                .collect();
            if alive.len() >= 4 && alive.len() < blk.faces.len() {
                let before = blk.faces.len();
                let mut i = 0usize;
                blk.faces.retain(|_| {
                    let ok = alive.contains(&i);
                    i += 1;
                    ok
                });
                *faces_cleaned += before - blk.faces.len();
            }
        }
        kept.push(blk);
    }
    *blocks = kept;
    removed
}
