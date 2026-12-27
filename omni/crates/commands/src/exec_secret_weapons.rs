//! Deterministic atomic executors for secret-weapon commands (`SetupSkyboxSync`, `SetupPortalPair`).
//!
//! Zero `std::fs`, zero `unsafe`, zero raw stdlib float trig (`glam` `libm` only).

use std::collections::BTreeMap;

use glam::DVec3;
use omni_map::{Entity, Map};

use crate::command_types_secret::{DEFAULT_SKYBOX_SYNC_SCALE, SkyboxSyncSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
pub(crate) use crate::exec_secret_portal::exec_setup_portal_pair;
use crate::targets::{ensure_name_unique, format_origin, push_unique_id};

const EXP_SKYBOX_SYNC: &str = r#"{"cmd":"setup_skybox_sync","name":"sky_sync_scale","measure_target":"world_mover","measure_reference":[0,0,0],"target":"sky_prop","target_reference":[0,0,-4096]}"#;

const MIN_SAFE_FARZ_HU: u32 = 49_152;
const DEFAULT_FOG_COLOR: &str = "185 204 226";
const DEFAULT_FOG_START: &str = "4096";
const DEFAULT_FOG_END: &str = "24576";
const DEFAULT_FOG_MAX_DENSITY: &str = "0.85";

pub(crate) fn exec_setup_skybox_sync(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &SkyboxSyncSpec,
) -> Result<(), CommandError> {
    let base = require_non_empty(&spec.name, "name", "setup_skybox_sync", EXP_SKYBOX_SYNC)?;
    let measure_target = require_non_empty(
        &spec.measure_target,
        "measure_target",
        "setup_skybox_sync",
        EXP_SKYBOX_SYNC,
    )?;
    let target = require_non_empty(&spec.target, "target", "setup_skybox_sync", EXP_SKYBOX_SYNC)?;
    let world_ref_pos = finite_dvec3(
        spec.measure_reference,
        "measure_reference",
        "setup_skybox_sync",
        EXP_SKYBOX_SYNC,
    )?;
    let sky_ref_pos = finite_dvec3(
        spec.target_reference,
        "target_reference",
        "setup_skybox_sync",
        EXP_SKYBOX_SYNC,
    )?;

    let scale = spec.scale.unwrap_or(DEFAULT_SKYBOX_SYNC_SCALE);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(invalid(
            "setup_skybox_sync",
            format!("scale must be finite and > 0.0, got {scale}"),
            EXP_SKYBOX_SYNC,
        ));
    }
    let measure_type = spec.measure_type.unwrap_or(0);
    if measure_type > 1 {
        return Err(invalid(
            "setup_skybox_sync",
            format!("measure_type must be 0 (Position) or 1 (Eye position), got {measure_type}"),
            EXP_SKYBOX_SYNC,
        ));
    }

    let world_ref_name = format!("{base}_world_ref");
    let sky_ref_name = format!("{base}_sky_ref");
    for nm in [base, world_ref_name.as_str(), sky_ref_name.as_str()] {
        ensure_name_unique(ctx.map, nm, None)?;
    }

    let map_hash = ctx.map_hash();
    let mut sub_idx = 0u32;

    let world_ref = make_point_entity(
        ctx.next_id_with_hash('e', &map_hash, cmd_bytes, next_sub(&mut sub_idx)),
        "info_target",
        &world_ref_name,
        world_ref_pos,
    );
    let sky_ref = make_point_entity(
        ctx.next_id_with_hash('e', &map_hash, cmd_bytes, next_sub(&mut sub_idx)),
        "info_target",
        &sky_ref_name,
        sky_ref_pos,
    );

    let mut mover = make_point_entity(
        ctx.next_id_with_hash('e', &map_hash, cmd_bytes, next_sub(&mut sub_idx)),
        "logic_measure_movement",
        base,
        sky_ref_pos,
    );
    mover
        .properties
        .insert("MeasureTarget".to_owned(), measure_target.to_owned());
    mover
        .properties
        .insert("MeasureReference".to_owned(), world_ref_name);
    mover
        .properties
        .insert("Target".to_owned(), target.to_owned());
    mover
        .properties
        .insert("TargetReference".to_owned(), sky_ref_name);
    mover
        .properties
        .insert("TargetScale".to_owned(), fmt_clean_f64(scale));
    mover
        .properties
        .insert("MeasureType".to_owned(), measure_type.to_string());

    for ent in [world_ref, sky_ref, mover] {
        ctx.outcome.created_ids.push(ent.id.clone());
        ctx.map.entities.push(ent);
    }

    if spec.ensure_sky_camera.unwrap_or(true) {
        sync_fog_and_sky_camera(
            ctx,
            &map_hash,
            cmd_bytes,
            &mut sub_idx,
            world_ref_pos,
            sky_ref_pos,
        );
    }
    Ok(())
}

fn sync_fog_and_sky_camera(
    ctx: &mut ExecContext<'_>,
    map_hash: &blake3::Hash,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    world_ref_pos: DVec3,
    sky_ref_pos: DVec3,
) {
    let min_farz = compute_safe_farz(ctx.map);
    let (fog_start, fog_end, fog_color, fog_max_density) =
        ensure_fog_controller(ctx, map_hash, cmd_bytes, sub_idx, world_ref_pos, min_farz);

    let mut found_cam = false;
    for ent in &mut ctx.map.entities {
        if ent.classname.eq_ignore_ascii_case("sky_camera") {
            found_cam = true;
            let before = ent.properties.clone();
            // Hard Source Rule: exact UNDIVIDED world-unit fog distances (Source divides by scale).
            set_prop_ci(&mut ent.properties, "fogenable", "1".to_owned());
            set_prop_ci(&mut ent.properties, "fogstart", fog_start.clone());
            set_prop_ci(&mut ent.properties, "fogend", fog_end.clone());
            set_prop_ci(&mut ent.properties, "fogcolor", fog_color.clone());
            set_prop_ci(
                &mut ent.properties,
                "fogmaxdensity",
                fog_max_density.clone(),
            );
            if ent.properties != before {
                push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
            }
        }
    }

    if !found_cam {
        let id = ctx.next_id_with_hash('e', map_hash, cmd_bytes, next_sub(sub_idx));
        let cam = Entity::point(id.clone(), "sky_camera")
            .with_property("origin", format_origin(sky_ref_pos))
            .with_property("scale", "16")
            .with_property("fogenable", "1")
            .with_property("fogblend", "0")
            .with_property("use_angles", "0")
            .with_property("fogcolor", fog_color)
            .with_property("fogstart", fog_start)
            .with_property("fogend", fog_end)
            .with_property("fogmaxdensity", fog_max_density);
        ctx.outcome.created_ids.push(id);
        ctx.map.entities.push(cam);
    }
}

fn ensure_fog_controller(
    ctx: &mut ExecContext<'_>,
    map_hash: &blake3::Hash,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    anchor: DVec3,
    min_farz: u32,
) -> (String, String, String, String) {
    if let Some(ent) = ctx
        .map
        .entities
        .iter_mut()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
    {
        let before = ent.properties.clone();
        set_prop_ci(&mut ent.properties, "fogenable", "1".to_owned());
        let sf = prop_ci(ent, "spawnflags")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(0);
        if (sf & 1) == 0 {
            set_prop_ci(&mut ent.properties, "spawnflags", (sf | 1).to_string());
        }
        let farz_ok = prop_ci(ent, "farz")
            .and_then(|v| v.parse::<f64>().ok())
            .is_some_and(|f| f.is_finite() && f >= f64::from(min_farz));
        if !farz_ok {
            set_prop_ci(&mut ent.properties, "farz", min_farz.to_string());
        }
        let fog_start = prop_ci(ent, "fogstart")
            .unwrap_or(DEFAULT_FOG_START)
            .to_owned();
        let fog_end = prop_ci(ent, "fogend").unwrap_or(DEFAULT_FOG_END).to_owned();
        let fog_color = prop_ci(ent, "fogcolor")
            .unwrap_or(DEFAULT_FOG_COLOR)
            .to_owned();
        let fog_density = prop_ci(ent, "fogmaxdensity")
            .unwrap_or(DEFAULT_FOG_MAX_DENSITY)
            .to_owned();
        if ent.properties != before {
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }
        return (fog_start, fog_end, fog_color, fog_density);
    }

    let id = ctx.next_id_with_hash('e', map_hash, cmd_bytes, next_sub(sub_idx));
    let fog = Entity::point(id.clone(), "env_fog_controller")
        .with_property("origin", format_origin(anchor))
        .with_property("fogenable", "1")
        .with_property("spawnflags", "1")
        .with_property("farz", min_farz.to_string())
        .with_property("fogcolor", DEFAULT_FOG_COLOR)
        .with_property("fogstart", DEFAULT_FOG_START)
        .with_property("fogend", DEFAULT_FOG_END)
        .with_property("fogmaxdensity", DEFAULT_FOG_MAX_DENSITY);
    ctx.outcome.created_ids.push(id);
    ctx.map.entities.push(fog);
    (
        DEFAULT_FOG_START.to_owned(),
        DEFAULT_FOG_END.to_owned(),
        DEFAULT_FOG_COLOR.to_owned(),
        DEFAULT_FOG_MAX_DENSITY.to_owned(),
    )
}

fn compute_safe_farz(map: &Map) -> u32 {
    let mut mn = DVec3::splat(f64::INFINITY);
    let mut mx = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for b in &map.blocks {
        if let Ok(a) = b.bounds() {
            mn = mn.min(a.min);
            mx = mx.max(a.max);
            any = true;
        }
    }
    if any && mn.is_finite() && mx.is_finite() {
        let diag = (mx - mn).length();
        if diag.is_finite() {
            return ((diag + 8192.0).ceil() as u32).max(MIN_SAFE_FARZ_HU);
        }
    }
    MIN_SAFE_FARZ_HU
}

pub(crate) fn make_point_entity(id: String, classname: &str, name: &str, pos: DVec3) -> Entity {
    let mut ent = Entity::point(id, classname);
    ent.name = Some(name.to_owned());
    ent.properties
        .insert("targetname".to_owned(), name.to_owned());
    ent.properties
        .insert("origin".to_owned(), format_origin(pos));
    ent
}

pub(crate) fn require_non_empty<'a>(
    raw: &'a str,
    field: &'static str,
    command: &'static str,
    expected: &'static str,
) -> Result<&'a str, CommandError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(invalid(
            command,
            format!("{field} must be non-empty"),
            expected,
        ));
    }
    Ok(trimmed)
}

pub(crate) fn finite_dvec3(
    arr: [f64; 3],
    field: &'static str,
    command: &'static str,
    expected: &'static str,
) -> Result<DVec3, CommandError> {
    let v = DVec3::from_array(arr);
    if !v.is_finite() {
        return Err(invalid(
            command,
            format!("{field} must contain finite coordinates"),
            expected,
        ));
    }
    Ok(v)
}

pub(crate) fn next_sub(sub_idx: &mut u32) -> u32 {
    let cur = *sub_idx;
    *sub_idx = sub_idx.saturating_add(1);
    cur
}

pub(crate) fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-9 { 0.0 } else { v }
}

pub(crate) fn fmt_clean_f64(v: f64) -> String {
    let cleaned = clean_zero(v);
    let s = format!("{cleaned:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

fn set_prop_ci(props: &mut BTreeMap<String, String>, key: &str, value: String) {
    if let Some(existing) = props.keys().find(|k| k.eq_ignore_ascii_case(key)).cloned() {
        props.insert(existing, value);
    } else {
        props.insert(key.to_owned(), value);
    }
}
