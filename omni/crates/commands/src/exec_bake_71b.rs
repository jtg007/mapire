//! Atomic undoable executors for Phase 7 Paket 7.1b Propper++ & True-Scale commands:
//! `BakeBrushesToProp`, `UnbakePropToBrushes`, and `ApplyScaledPropBake`.
//!
//! Zero `std::fs`, zero `unsafe`, zero raw stdlib float trig.

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{
    Entity, FOLIAGE_VRAD_FLAGS, MAX_STUDIOHDR_MODELNAME_LEN, Map, PROPPER_ID_KEY,
    SCALE_CACHE_KEY_PROP, SCALE_FACTOR_KEY, SCALE_SOURCE_MODEL_KEY, block_has_displacement,
    build_propper_static_entity, is_identity_prop_scale, normalize_mprefab_posix_path,
    restore_propper_blocks_world, validate_mprefab_asset_id, validate_prop_scale,
};

use crate::command::{
    ApplyScaledPropBakeCmd, BakeBrushesToPropCmd, Command, UnbakePropToBrushesCmd,
};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::targets::push_unique_id;

pub(crate) fn exec_bake_71b(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::BakeBrushesToProp(spec) => exec_bake_brushes_to_prop(ctx, spec),
        Command::UnbakePropToBrushes(spec) => exec_unbake_prop_to_brushes(ctx, cmd_bytes, spec),
        Command::ApplyScaledPropBake(spec) => exec_apply_scaled_prop_bake(ctx, spec),
        _ => unreachable!("non-7.1b command routed to exec_bake_71b"),
    }
}

fn exec_bake_brushes_to_prop(
    ctx: &mut ExecContext<'_>,
    spec: &BakeBrushesToPropCmd,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"bake_brushes_to_prop","block_ids":["b-1"],"prop_id":"arch_a1b2c3","model_path":"models/omni_propper/arch_a1b2c3/arch_a1b2c3.mdl","anchor_hu":[0,0,0],"solid":true,"source_sha256":""}"#;
    if spec.block_ids.is_empty() {
        return Err(invalid(
            "bake_brushes_to_prop",
            "block_ids must be non-empty",
            EXP,
        ));
    }
    if !spec.anchor_hu.iter().all(|v| v.is_finite()) {
        return Err(invalid(
            "bake_brushes_to_prop",
            "anchor_hu coordinates must be finite",
            EXP,
        ));
    }
    let prop_id = validate_mprefab_asset_id(&spec.prop_id)
        .map_err(|msg| invalid("bake_brushes_to_prop", msg, EXP))?;
    let model_path = normalize_mprefab_posix_path(&spec.model_path)
        .map_err(|msg| invalid("bake_brushes_to_prop", msg, EXP))?;
    if !model_path.is_ascii() || model_path.len() > MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(invalid(
            "bake_brushes_to_prop",
            format!(
                "model_path '{model_path}' exceeds {MAX_STUDIOHDR_MODELNAME_LEN}-byte ASCII studiohdr_t.name[64] limit"
            ),
            EXP,
        ));
    }

    let wanted: BTreeSet<&str> = spec.block_ids.iter().map(String::as_str).collect();
    let mut matched_world = BTreeSet::new();
    let mut matched_ent = BTreeSet::new();
    for blk in &ctx.map.blocks {
        if wanted.contains(blk.id.as_str()) {
            if block_has_displacement(blk) {
                return Err(invalid(
                    "bake_brushes_to_prop",
                    format!(
                        "block '{}' contains a displacement; displacements cannot be Propper++-baked into flat static props",
                        blk.id
                    ),
                    EXP,
                ));
            }
            matched_world.insert(blk.id.clone());
        }
    }
    for ent in &ctx.map.entities {
        for blk in &ent.blocks {
            if wanted.contains(blk.id.as_str()) {
                if block_has_displacement(blk) {
                    return Err(invalid(
                        "bake_brushes_to_prop",
                        format!(
                            "block '{}' contains a displacement; displacements cannot be Propper++-baked into flat static props",
                            blk.id
                        ),
                        EXP,
                    ));
                }
                matched_ent.insert(blk.id.clone());
            }
        }
    }
    let brush_count = matched_world.len() + matched_ent.len();
    if brush_count == 0 {
        return Err(invalid(
            "bake_brushes_to_prop",
            "no matching block IDs found in map",
            EXP,
        ));
    }

    // Remove matched worldspawn solids.
    if !matched_world.is_empty() {
        let mut kept = Vec::with_capacity(ctx.map.blocks.len());
        for blk in ctx.map.blocks.drain(..) {
            if matched_world.contains(&blk.id) {
                push_unique_id(&mut ctx.outcome.deleted_ids, blk.id);
            } else {
                kept.push(blk);
            }
        }
        ctx.map.blocks = kept;
    }

    // Remove matched brush-entity solids and drop any brush entity emptied of all blocks.
    if !matched_ent.is_empty() {
        let mut kept_ents = Vec::with_capacity(ctx.map.entities.len());
        for mut ent in ctx.map.entities.drain(..) {
            let before = ent.blocks.len();
            if before == 0 {
                kept_ents.push(ent);
                continue;
            }
            let mut kept_blks = Vec::with_capacity(before);
            for blk in ent.blocks.drain(..) {
                if matched_ent.contains(&blk.id) {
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

    let ent_id = alloc_propper_entity_id(ctx.map, ctx.used_ids);
    let prop_ent = build_propper_static_entity(
        &prop_id,
        &model_path,
        spec.anchor_hu,
        brush_count,
        spec.solid,
        &spec.source_sha256,
        ent_id.clone(),
    );
    ctx.used_ids.insert(ent_id.clone());
    ctx.outcome.created_ids.push(ent_id);
    ctx.map.entities.push(prop_ent);
    Ok(())
}

fn exec_unbake_prop_to_brushes(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &UnbakePropToBrushesCmd,
) -> Result<(), CommandError> {
    const EXP: &str =
        r#"{"cmd":"unbake_prop_to_brushes","entity_id":"propper_001","backup":{...}}"#;
    let target_id = spec.entity_id.trim();
    if target_id.is_empty() {
        return Err(invalid(
            "unbake_prop_to_brushes",
            "entity_id must be non-empty",
            EXP,
        ));
    }
    if spec.backup.blocks_local.is_empty() {
        return Err(invalid(
            "unbake_prop_to_brushes",
            "backup.blocks_local must contain at least one block",
            EXP,
        ));
    }

    let Some(pos) = ctx.map.entities.iter().position(|e| e.id == target_id) else {
        return Err(invalid(
            "unbake_prop_to_brushes",
            format!("entity '{target_id}' not found in map"),
            EXP,
        ));
    };
    if !ctx.map.entities[pos]
        .classname
        .trim()
        .eq_ignore_ascii_case("prop_static")
    {
        return Err(invalid(
            "unbake_prop_to_brushes",
            format!(
                "entity '{target_id}' is '{}', expected 'prop_static'",
                ctx.map.entities[pos].classname
            ),
            EXP,
        ));
    }
    let ent_propper_id = prop_ci(&ctx.map.entities[pos], PROPPER_ID_KEY);
    if ent_propper_id != Some(spec.backup.prop_id.as_str()) {
        return Err(invalid(
            "unbake_prop_to_brushes",
            format!(
                "entity '{target_id}' {PROPPER_ID_KEY} ({:?}) does not match backup.prop_id ('{}')",
                ent_propper_id, spec.backup.prop_id
            ),
            EXP,
        ));
    }

    let ent = ctx.map.entities.remove(pos);
    let origin = ent
        .origin()
        .map(|v| v.to_array())
        .filter(|a| a.iter().all(|v| v.is_finite()))
        .unwrap_or(spec.backup.anchor_hu);
    let angles = parse_angles_pyr(prop_ci(&ent, "angles"));
    push_unique_id(&mut ctx.outcome.deleted_ids, ent.id);

    let mut existing_names: BTreeSet<String> = ctx
        .map
        .blocks
        .iter()
        .filter_map(|b| b.name.clone())
        .chain(
            ctx.map
                .entities
                .iter()
                .flat_map(|e| e.blocks.iter().filter_map(|b| b.name.clone())),
        )
        .collect();

    let mut sub_idx = 0u32;
    let restored = restore_propper_blocks_world(&spec.backup, origin, angles, || {
        let id = ctx.next_id('b', cmd_bytes, sub_idx);
        sub_idx = sub_idx.saturating_add(1);
        id
    });
    for mut blk in restored {
        if let Some(ref name) = blk.name {
            if existing_names.contains(name) {
                blk.name = None;
            } else {
                existing_names.insert(name.clone());
            }
        }
        ctx.used_ids.insert(blk.id.clone());
        ctx.outcome.created_ids.push(blk.id.clone());
        ctx.map.blocks.push(blk);
    }
    Ok(())
}

fn exec_apply_scaled_prop_bake(
    ctx: &mut ExecContext<'_>,
    spec: &ApplyScaledPropBakeCmd,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"apply_scaled_prop_bake","entity_ids":["e-1"],"source_model":"models/props/foo.mdl","baked_model":"models/mapire_scaled/sp_foo_s135_0123456789.mdl","scale":1.35,"cache_key":"","is_foliage":false,"has_phy":true}"#;
    if spec.entity_ids.is_empty() {
        return Err(invalid(
            "apply_scaled_prop_bake",
            "entity_ids must be non-empty",
            EXP,
        ));
    }
    let q_scale = validate_prop_scale(spec.scale, false)
        .map_err(|msg| invalid("apply_scaled_prop_bake", msg, EXP))?;
    let identity = is_identity_prop_scale(q_scale);
    let norm_source = normalize_mprefab_posix_path(&spec.source_model)
        .map_err(|msg| invalid("apply_scaled_prop_bake", msg, EXP))?;
    let norm_baked = if identity {
        norm_source.clone()
    } else {
        let m = normalize_mprefab_posix_path(&spec.baked_model)
            .map_err(|msg| invalid("apply_scaled_prop_bake", msg, EXP))?;
        if !m.is_ascii() || m.len() > MAX_STUDIOHDR_MODELNAME_LEN {
            return Err(invalid(
                "apply_scaled_prop_bake",
                format!(
                    "baked_model '{m}' exceeds {MAX_STUDIOHDR_MODELNAME_LEN}-byte ASCII studiohdr_t.name[64] limit"
                ),
                EXP,
            ));
        }
        m
    };

    let wanted: BTreeSet<&str> = spec.entity_ids.iter().map(String::as_str).collect();
    let solid_val = if spec.has_phy { "6" } else { "0" };
    let clean_key = spec.cache_key.trim().to_ascii_lowercase();
    let mut matched_any = false;

    for ent in &mut ctx.map.entities {
        if !wanted.contains(ent.id.as_str())
            || !ent.classname.trim().eq_ignore_ascii_case("prop_static")
        {
            continue;
        }
        matched_any = true;
        let before = ent.clone();
        remove_prop_ci(&mut ent.properties, "modelscale");
        remove_prop_ci(&mut ent.properties, "uniformscale");

        if identity {
            set_prop_ci(&mut ent.properties, "model", norm_source.clone());
            remove_prop_ci(&mut ent.properties, SCALE_SOURCE_MODEL_KEY);
            remove_prop_ci(&mut ent.properties, SCALE_FACTOR_KEY);
            remove_prop_ci(&mut ent.properties, SCALE_CACHE_KEY_PROP);
        } else {
            // Preserve the original canonical 1:1 model across repeated re-scales (1.25 -> 1.75).
            let existing_src = prop_ci(ent, SCALE_SOURCE_MODEL_KEY)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            set_prop_ci(&mut ent.properties, "model", norm_baked.clone());
            set_prop_ci(
                &mut ent.properties,
                SCALE_SOURCE_MODEL_KEY,
                existing_src.unwrap_or_else(|| norm_source.clone()),
            );
            set_prop_ci(
                &mut ent.properties,
                SCALE_FACTOR_KEY,
                format!("{q_scale:.2}"),
            );
            set_prop_ci(&mut ent.properties, SCALE_CACHE_KEY_PROP, clean_key.clone());
        }

        set_prop_ci(&mut ent.properties, "solid", solid_val.to_owned());
        if spec.is_foliage {
            for (k, v) in FOLIAGE_VRAD_FLAGS {
                set_prop_ci(&mut ent.properties, k, (*v).to_owned());
            }
        }
        if *ent != before {
            push_unique_id(&mut ctx.outcome.modified_ids, ent.id.clone());
        }
    }

    if !matched_any {
        return Err(invalid(
            "apply_scaled_prop_bake",
            "no matching prop_static entities found for entity_ids",
            EXP,
        ));
    }
    Ok(())
}

fn alloc_propper_entity_id(map: &Map, used_ids: &mut BTreeSet<String>) -> String {
    let mut max_n = 0u32;
    let mut scan = |s: &str| {
        if let Some(rest) = s.strip_prefix("propper_")
            && let Ok(n) = rest.parse::<u32>()
        {
            max_n = max_n.max(n);
        }
    };
    for ent in &map.entities {
        scan(&ent.id);
    }
    for id in used_ids.iter() {
        scan(id);
    }
    let mut n = max_n.saturating_add(1);
    loop {
        let cand = format!("propper_{n:03}");
        let taken = used_ids.contains(&cand) || map.entities.iter().any(|e| e.id == cand);
        if !taken {
            used_ids.insert(cand.clone());
            return cand;
        }
        n = n.saturating_add(1);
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

fn remove_prop_ci(props: &mut BTreeMap<String, String>, key: &str) {
    props.retain(|k, _| !k.eq_ignore_ascii_case(key));
}

fn parse_angles_pyr(raw: Option<&str>) -> [f64; 3] {
    let Some(s) = raw else {
        return [0.0; 3];
    };
    let mut out = [0.0; 3];
    for (i, tok) in s.split_whitespace().take(3).enumerate() {
        if let Ok(v) = tok.parse::<f64>()
            && v.is_finite()
        {
            out[i] = v;
        }
    }
    out
}
