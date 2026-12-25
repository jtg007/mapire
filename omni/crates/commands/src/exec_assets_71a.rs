//! Atomic undoable executors for Phase 7 Paket 7.1a `.mprefab` commands:
//! `PlaceMprefab`, `ReplaceBlockoutWithMprefab`, and `HotReloadMprefab`.
//!
//! Zero `std::fs`, zero `unsafe`, zero raw stdlib float trig.

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{
    Block, BlockoutSealerMode, Entity, FOLIAGE_VRAD_FLAGS, MPREFAB_ID_KEY, MPREFAB_INST_KEY,
    MPREFAB_PATH_KEY, MPREFAB_ROLE_KEY, MPREFAB_ROLE_PLAYERCLIP_CORE, MPREFAB_ROLE_PROP,
    MPREFAB_ROLE_VIS_BLOCKER, MPREFAB_ROLE_VIS_SEALER, MPREFAB_ROLE_ZONE, MPREFAB_SHA256_KEY, Map,
    MprefabPlacementConfig, build_mprefab_placement, is_foliage_model,
    normalize_mprefab_posix_path, plan_blockout_replace, safe_default_skin_for_model,
};

use crate::command::{Command, HotReloadMprefabCmd, PlaceMprefabCmd, ReplaceBlockoutCmd};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::targets::push_unique_id;

const LEGACY_BLOCKOUT_VIS_SEALER_ROLE: &str = "blockout_vis_sealer";
const MPREFAB_EMIT_VIS_KEY: &str = "_omni_mprefab_emit_vis";
const MPREFAB_EMIT_ZONES_KEY: &str = "_omni_mprefab_emit_zones";

pub(crate) fn exec_assets_71a(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::PlaceMprefab(spec) => exec_place_mprefab(ctx, cmd_bytes, spec),
        Command::ReplaceBlockoutWithMprefab(spec) => exec_replace_blockout(ctx, cmd_bytes, spec),
        Command::HotReloadMprefab(spec) => exec_hot_reload_mprefab(ctx, cmd_bytes, spec),
        _ => unreachable!("non-7.1a command routed to exec_assets_71a"),
    }
}

fn exec_place_mprefab(
    ctx: &mut ExecContext<'_>,
    _cmd_bytes: &[u8],
    spec: &PlaceMprefabCmd,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"place_mprefab","manifest":{...},"source_sha256":"","origin":[0,0,0],"yaw_deg":0,"scale":1,"emit_vis_blockers":true,"emit_zones":true,"bundle_path_hint":""}"#;
    let inst_id = alloc_mprefab_inst_id(ctx.map, ctx.used_ids);
    let sha = non_empty_opt(&spec.source_sha256);
    let cfg = MprefabPlacementConfig {
        origin_hu: spec.origin,
        yaw_deg: spec.yaw_deg,
        scale: spec.scale,
        emit_vis_blockers: spec.emit_vis_blockers,
        emit_zones: spec.emit_zones,
        bundle_path_hint: spec.bundle_path_hint.clone(),
    };
    let mut placed = build_mprefab_placement(&spec.manifest, &inst_id, &cfg, sha)
        .map_err(|msg| invalid("place_mprefab", msg, EXP))?;
    persist_emit_flags(
        &mut placed.prop_entity.properties,
        spec.emit_vis_blockers,
        spec.emit_zones,
    );

    let prop_id = placed.prop_entity.id.clone();
    ctx.used_ids.insert(prop_id.clone());
    ctx.outcome.created_ids.push(prop_id);
    ctx.map.entities.push(placed.prop_entity);

    for blk in placed.vis_blocks {
        ctx.used_ids.insert(blk.id.clone());
        ctx.outcome.created_ids.push(blk.id.clone());
        ctx.map.blocks.push(blk);
    }
    for ent in placed.zone_entities {
        record_and_push_entity(ctx, ent);
    }
    Ok(())
}

fn exec_replace_blockout(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &ReplaceBlockoutCmd,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"replace_blockout_with_mprefab","block_ids":["b-1"],"manifest":{...},"source_sha256":"","mode":"worldspawn_vis_nodraw","inset_hu":16,"yaw_deg":0,"scale":1,"emit_zones":true,"bundle_path_hint":"","anchor_override":null}"#;
    if let Some(anchor) = spec.anchor_override
        && !anchor.iter().all(|v| v.is_finite())
    {
        return Err(invalid(
            "replace_blockout_with_mprefab",
            "anchor_override coordinates must be finite",
            EXP,
        ));
    }

    let inst_id = alloc_mprefab_inst_id(ctx.map, ctx.used_ids);
    let sha = non_empty_opt(&spec.source_sha256);

    // Gather matching blocks across both worldspawn AND brush entities so blockouts tied to
    // `func_detail` / brush entities are replaced cleanly and empty containers are pruned.
    let (scratch_map, matched_world_ids, matched_ent_blocks) =
        collect_blockout_scratch_map(ctx.map, &spec.block_ids);
    if scratch_map.blocks.is_empty() {
        return Err(invalid(
            "replace_blockout_with_mprefab",
            "no matching blockout block IDs found in map",
            EXP,
        ));
    }

    let mut sub_idx = 0u32;
    let plan = plan_blockout_replace(
        &scratch_map,
        &spec.block_ids,
        &spec.manifest,
        sha,
        spec.mode,
        spec.inset_hu,
        spec.yaw_deg,
        spec.scale,
        &spec.bundle_path_hint,
        &inst_id,
        || {
            let id = ctx.next_id('b', cmd_bytes, sub_idx);
            sub_idx = sub_idx.saturating_add(1);
            id
        },
    )
    .map_err(|msg| invalid("replace_blockout_with_mprefab", msg, EXP))?;

    let placement = if let Some(anchor) = spec.anchor_override {
        let cfg = MprefabPlacementConfig {
            origin_hu: anchor,
            yaw_deg: spec.yaw_deg,
            scale: spec.scale,
            emit_vis_blockers: spec.mode != BlockoutSealerMode::WorldspawnVisNodraw,
            emit_zones: spec.emit_zones,
            bundle_path_hint: spec.bundle_path_hint.clone(),
        };
        build_mprefab_placement(&spec.manifest, &inst_id, &cfg, sha)
            .map_err(|msg| invalid("replace_blockout_with_mprefab", msg, EXP))?
    } else {
        plan.placement
    };

    // 1) Remove source worldspawn blockout solids.
    if !matched_world_ids.is_empty() {
        let mut kept = Vec::with_capacity(ctx.map.blocks.len());
        for blk in ctx.map.blocks.drain(..) {
            if matched_world_ids.contains(&blk.id) {
                push_unique_id(&mut ctx.outcome.deleted_ids, blk.id);
            } else {
                kept.push(blk);
            }
        }
        ctx.map.blocks = kept;
    }

    // 2) Remove source brush-entity blockout solids and drop any brush entity left with 0 blocks.
    if !matched_ent_blocks.is_empty() {
        let mut kept_ents = Vec::with_capacity(ctx.map.entities.len());
        for mut ent in ctx.map.entities.drain(..) {
            let before = ent.blocks.len();
            if before == 0 {
                kept_ents.push(ent);
                continue;
            }
            let mut kept_blks = Vec::with_capacity(before);
            for blk in ent.blocks.drain(..) {
                if matched_ent_blocks.contains(&blk.id) {
                    push_unique_id(&mut ctx.outcome.deleted_ids, blk.id);
                } else {
                    kept_blks.push(blk);
                }
            }
            if kept_blks.is_empty() {
                push_unique_id(&mut ctx.outcome.deleted_ids, ent.id);
            } else {
                if kept_blks.len() != before {
                    push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
                }
                ent.blocks = kept_blks;
                kept_ents.push(ent);
            }
        }
        ctx.map.entities = kept_ents;
    }

    // 3) Insert replacement `prop_static` first so callers find it at `created_ids[0]`.
    let mut prop_entity = placement.prop_entity;
    persist_emit_flags(
        &mut prop_entity.properties,
        spec.mode != BlockoutSealerMode::WorldspawnVisNodraw,
        spec.emit_zones,
    );
    let prop_id = prop_entity.id.clone();
    ctx.used_ids.insert(prop_id.clone());
    ctx.outcome.created_ids.push(prop_id);
    ctx.map.entities.push(prop_entity);

    // 4) Insert opening-preserving sealers (worldspawn VIS nodraw or `func_detail` playerclip).
    match spec.mode {
        BlockoutSealerMode::WorldspawnVisNodraw => {
            for blk in plan.sealer_blocks {
                ctx.used_ids.insert(blk.id.clone());
                ctx.outcome.created_ids.push(blk.id.clone());
                ctx.map.blocks.push(blk);
            }
        }
        BlockoutSealerMode::PlayerclipCore => {
            if !plan.sealer_blocks.is_empty() {
                let eid = ctx.next_id('e', cmd_bytes, sub_idx);
                let mut clip_ent = Entity::brush(eid, "func_detail", plan.sealer_blocks)
                    .with_name(format!("{}_playerclip", spec.manifest.asset_id));
                insert_mprefab_entity_meta(
                    &mut clip_ent.properties,
                    &spec.manifest.asset_id,
                    &inst_id,
                    MPREFAB_ROLE_PLAYERCLIP_CORE,
                    sha,
                    spec.bundle_path_hint.trim(),
                );
                record_and_push_entity(ctx, clip_ent);
            }
        }
        BlockoutSealerMode::RemoveBlockout => {}
    }

    // 5) Insert manifest VIS blockers (already empty in WorldspawnVisNodraw mode) and optional zones.
    for blk in placement.vis_blocks {
        ctx.used_ids.insert(blk.id.clone());
        ctx.outcome.created_ids.push(blk.id.clone());
        ctx.map.blocks.push(blk);
    }
    if spec.emit_zones {
        for ent in placement.zone_entities {
            record_and_push_entity(ctx, ent);
        }
    }
    Ok(())
}

struct ReloadInstance {
    prop_id: String,
    inst_id: String,
    origin_hu: [f64; 3],
    yaw_deg: f64,
    scale: f64,
    path_hint: String,
    has_blockout_sealer: bool,
    emit_vis_pref: Option<bool>,
    emit_zones_pref: Option<bool>,
    had_manifest_vis: bool,
    had_zones: bool,
}

fn exec_hot_reload_mprefab(
    ctx: &mut ExecContext<'_>,
    _cmd_bytes: &[u8],
    spec: &HotReloadMprefabCmd,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"hot_reload_mprefab","manifest":{...},"new_source_sha256":"","bundle_path_hint":"","sync_vis_and_zones":true}"#;
    spec.manifest
        .validate()
        .map_err(|msg| invalid("hot_reload_mprefab", msg, EXP))?;
    let model = normalize_mprefab_posix_path(&spec.manifest.model_path)
        .map_err(|msg| invalid("hot_reload_mprefab", msg, EXP))?;
    let solid_str = if spec.manifest.is_solid() { "6" } else { "0" };
    let eff_sha = non_empty_opt(&spec.new_source_sha256)
        .or(spec.manifest.source_sha256.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let hint_override = non_empty_opt(&spec.bundle_path_hint);
    let target_asset_id = spec.manifest.asset_id.as_str();

    let mut instances = Vec::new();
    for ent in &mut ctx.map.entities {
        if prop_ci(ent, MPREFAB_ID_KEY) != Some(target_asset_id) {
            continue;
        }
        let role = prop_ci(ent, MPREFAB_ROLE_KEY);
        let is_prop = role == Some(MPREFAB_ROLE_PROP)
            || (role.is_none() && ent.classname.eq_ignore_ascii_case("prop_static"));
        if !is_prop {
            continue;
        }

        let before = ent.clone();
        set_prop_ci(&mut ent.properties, "model", model.clone());
        set_prop_ci(&mut ent.properties, "solid", solid_str.to_owned());
        if prop_ci(ent, "skin").is_none() {
            set_prop_ci(
                &mut ent.properties,
                "skin",
                safe_default_skin_for_model(&model).to_string(),
            );
        }
        if is_foliage_model(&model) {
            for (k, v) in FOLIAGE_VRAD_FLAGS {
                set_prop_ci(&mut ent.properties, k, v.to_owned());
            }
        }
        if let Some(sha) = eff_sha {
            set_prop_ci(&mut ent.properties, MPREFAB_SHA256_KEY, sha.to_owned());
        }
        let final_path = if let Some(h) = hint_override {
            set_prop_ci(&mut ent.properties, MPREFAB_PATH_KEY, h.to_owned());
            h.to_owned()
        } else {
            prop_ci(ent, MPREFAB_PATH_KEY).unwrap_or("").to_owned()
        };
        if *ent != before {
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }

        if spec.sync_vis_and_zones {
            let inst_id = prop_ci(ent, MPREFAB_INST_KEY).unwrap_or(&ent.id).to_owned();
            let origin_hu = ent.origin().map(|v| v.to_array()).unwrap_or([0.0; 3]);
            let yaw_deg = parse_angles_yaw(prop_ci(ent, "angles"));
            let scale = prop_ci(ent, "modelscale")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1.0);
            instances.push(ReloadInstance {
                prop_id: ent.id.clone(),
                inst_id,
                origin_hu,
                yaw_deg,
                scale,
                path_hint: final_path,
                has_blockout_sealer: false,
                emit_vis_pref: parse_bool_prop(prop_ci(ent, MPREFAB_EMIT_VIS_KEY)),
                emit_zones_pref: parse_bool_prop(prop_ci(ent, MPREFAB_EMIT_ZONES_KEY)),
                had_manifest_vis: false,
                had_zones: false,
            });
        }
    }

    if !spec.sync_vis_and_zones || instances.is_empty() {
        return Ok(());
    }

    for inst in &mut instances {
        inst.has_blockout_sealer = has_blockout_sealer_for_inst(ctx.map, &inst.inst_id);
        inst.had_manifest_vis = ctx.map.blocks.iter().any(|blk| {
            block_extra(blk, MPREFAB_INST_KEY) == Some(inst.inst_id.as_str())
                && block_extra(blk, MPREFAB_ROLE_KEY) == Some(MPREFAB_ROLE_VIS_BLOCKER)
        });
        inst.had_zones = ctx.map.entities.iter().any(|ent| {
            prop_ci(ent, MPREFAB_INST_KEY) == Some(inst.inst_id.as_str())
                && prop_ci(ent, MPREFAB_ROLE_KEY) == Some(MPREFAB_ROLE_ZONE)
        });
    }
    let reload_inst_ids: BTreeSet<&str> = instances.iter().map(|i| i.inst_id.as_str()).collect();

    // Remove ONLY manifest-emitted `vis_blocker` blocks; NEVER touch opening-preserving
    // `vis_sealer` / `blockout_vis_sealer` / `playerclip_core` or untagged blocks.
    let mut kept_blocks = Vec::with_capacity(ctx.map.blocks.len());
    for blk in ctx.map.blocks.drain(..) {
        let b_inst = block_extra(&blk, MPREFAB_INST_KEY);
        let b_role = block_extra(&blk, MPREFAB_ROLE_KEY);
        if b_role == Some(MPREFAB_ROLE_VIS_BLOCKER)
            && b_inst.is_some_and(|id| reload_inst_ids.contains(id))
        {
            push_unique_id(&mut ctx.outcome.deleted_ids, blk.id);
        } else {
            kept_blocks.push(blk);
        }
    }
    ctx.map.blocks = kept_blocks;

    // Remove ONLY manifest-emitted `zone` entities; preserve props and playerclip cores.
    let mut kept_ents = Vec::with_capacity(ctx.map.entities.len());
    for ent in ctx.map.entities.drain(..) {
        let e_inst = prop_ci(&ent, MPREFAB_INST_KEY);
        let e_role = prop_ci(&ent, MPREFAB_ROLE_KEY);
        if e_role == Some(MPREFAB_ROLE_ZONE)
            && e_inst.is_some_and(|id| reload_inst_ids.contains(id))
        {
            push_unique_id(&mut ctx.outcome.deleted_ids, ent.id);
        } else {
            kept_ents.push(ent);
        }
    }
    ctx.map.entities = kept_ents;

    for inst in instances {
        let want_vis =
            !inst.has_blockout_sealer && inst.emit_vis_pref.unwrap_or(inst.had_manifest_vis);
        let want_zones = inst.emit_zones_pref.unwrap_or(inst.had_zones);
        let cfg = MprefabPlacementConfig {
            origin_hu: inst.origin_hu,
            yaw_deg: inst.yaw_deg,
            scale: inst.scale,
            emit_vis_blockers: want_vis,
            emit_zones: want_zones,
            bundle_path_hint: inst.path_hint,
        };
        let rebuilt = build_mprefab_placement(&spec.manifest, &inst.inst_id, &cfg, eff_sha)
            .map_err(|msg| invalid("hot_reload_mprefab", msg, EXP))?;
        for blk in rebuilt.vis_blocks {
            ctx.used_ids.insert(blk.id.clone());
            ctx.outcome.created_ids.push(blk.id.clone());
            ctx.map.blocks.push(blk);
        }
        for ent in rebuilt.zone_entities {
            record_and_push_entity(ctx, ent);
        }
        let _ = inst.prop_id;
    }
    Ok(())
}

fn collect_blockout_scratch_map(
    map: &Map,
    block_ids: &[String],
) -> (Map, BTreeSet<String>, BTreeSet<String>) {
    let wanted: BTreeSet<&str> = block_ids.iter().map(String::as_str).collect();
    let mut scratch = Map::new();
    let mut matched_world = BTreeSet::new();
    let mut matched_ent = BTreeSet::new();
    for blk in &map.blocks {
        if wanted.contains(blk.id.as_str()) {
            matched_world.insert(blk.id.clone());
            scratch.blocks.push(blk.clone());
        }
    }
    for ent in &map.entities {
        for blk in &ent.blocks {
            if wanted.contains(blk.id.as_str()) {
                matched_ent.insert(blk.id.clone());
                scratch.blocks.push(blk.clone());
            }
        }
    }
    (scratch, matched_world, matched_ent)
}

fn alloc_mprefab_inst_id(map: &Map, used_ids: &mut BTreeSet<String>) -> String {
    let mut max_n = 0u32;
    let mut scan = |s: &str| {
        if let Some(rest) = s.strip_prefix("mp_")
            && let Ok(n) = rest.parse::<u32>()
        {
            max_n = max_n.max(n);
        }
    };
    for ent in &map.entities {
        scan(&ent.id);
        if let Some(inst) = prop_ci(ent, MPREFAB_INST_KEY) {
            scan(inst);
        }
    }
    for blk in &map.blocks {
        if let Some(inst) = block_extra(blk, MPREFAB_INST_KEY) {
            scan(inst);
        }
    }
    for id in used_ids.iter() {
        scan(id);
    }
    let mut n = max_n.saturating_add(1);
    loop {
        let cand = format!("mp_{n:03}");
        let taken = used_ids.contains(&cand) || map.entities.iter().any(|e| e.id == cand);
        if !taken {
            used_ids.insert(cand.clone());
            return cand;
        }
        n = n.saturating_add(1);
    }
}

fn has_blockout_sealer_for_inst(map: &Map, inst_id: &str) -> bool {
    let block_hit = map.blocks.iter().any(|blk| {
        block_extra(blk, MPREFAB_INST_KEY) == Some(inst_id)
            && matches!(
                block_extra(blk, MPREFAB_ROLE_KEY),
                Some(MPREFAB_ROLE_VIS_SEALER | LEGACY_BLOCKOUT_VIS_SEALER_ROLE)
            )
    });
    if block_hit {
        return true;
    }
    map.entities.iter().any(|ent| {
        prop_ci(ent, MPREFAB_INST_KEY) == Some(inst_id)
            && prop_ci(ent, MPREFAB_ROLE_KEY) == Some(MPREFAB_ROLE_PLAYERCLIP_CORE)
    })
}

fn record_and_push_entity(ctx: &mut ExecContext<'_>, ent: Entity) {
    ctx.used_ids.insert(ent.id.clone());
    for blk in &ent.blocks {
        ctx.used_ids.insert(blk.id.clone());
    }
    ctx.outcome.created_ids.push(ent.id.clone());
    ctx.map.entities.push(ent);
}

fn insert_mprefab_entity_meta(
    props: &mut BTreeMap<String, String>,
    asset_id: &str,
    inst_id: &str,
    role: &str,
    sha256: Option<&str>,
    path_hint: &str,
) {
    props.insert(MPREFAB_ID_KEY.to_owned(), asset_id.to_owned());
    props.insert(MPREFAB_INST_KEY.to_owned(), inst_id.to_owned());
    props.insert(MPREFAB_ROLE_KEY.to_owned(), role.to_owned());
    if let Some(sha) = sha256 {
        props.insert(MPREFAB_SHA256_KEY.to_owned(), sha.to_owned());
    }
    if !path_hint.is_empty() {
        props.insert(MPREFAB_PATH_KEY.to_owned(), path_hint.to_owned());
    }
}

fn block_extra<'a>(blk: &'a Block, key: &str) -> Option<&'a str> {
    blk.editor_meta
        .as_ref()
        .and_then(|m| m.extra_properties.get(key))
        .map(String::as_str)
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn set_prop_ci(props: &mut BTreeMap<String, String>, key: &str, value: String) {
    if let Some(existing) = props.keys().find(|k| k.eq_ignore_ascii_case(key)).cloned() {
        props.insert(existing, value);
    } else {
        props.insert(key.to_owned(), value);
    }
}

fn parse_angles_yaw(angles: Option<&str>) -> f64 {
    angles
        .and_then(|s| s.split_whitespace().nth(1))
        .and_then(|t| t.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
}

fn persist_emit_flags(props: &mut BTreeMap<String, String>, emit_vis: bool, emit_zones: bool) {
    props.insert(
        MPREFAB_EMIT_VIS_KEY.to_owned(),
        if emit_vis { "1" } else { "0" }.to_owned(),
    );
    props.insert(
        MPREFAB_EMIT_ZONES_KEY.to_owned(),
        if emit_zones { "1" } else { "0" }.to_owned(),
    );
}

fn parse_bool_prop(raw: Option<&str>) -> Option<bool> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "yes") => Some(true),
        Some("0" | "false" | "no") => Some(false),
        _ => None,
    }
}

fn non_empty_opt(s: &str) -> Option<&str> {
    let t = s.trim();
    (!t.is_empty()).then_some(t)
}
