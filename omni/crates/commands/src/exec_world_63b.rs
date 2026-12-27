//! Atomic undoable executors for Paket 6.3b world finishing commands:
//! `Build3dSkyboxRing`, `ApplyAtmosphereFinish`, `PlaceVisHelpers`, and `PlaceWorldFx`.

use std::collections::BTreeSet;

use omni_map::{
    AtmosphereFinishConfig, Block, EditorMeta, Entity, HILL_CORE_PREFIX as VIS_CORE_PREFIX,
    HILL_HINT_NAME as VIS_HINT_PLANE_ID, RopeChainSpec, SKYBOX_RING_TAG_KEY, SKYBOX_RING_TAG_VAL,
    SkyboxRingConfig, TracktrainSpec, VIS_HELPER_TAG, VisHelperConfig, WeatherSpec,
    build_3d_skybox_ring, build_roof_aware_weather, build_rope_chain, build_tracktrain_route,
    lift_map, plan_atmosphere_finish, plan_vis_helpers, resize_map,
};

use crate::command::{Command, WorldFxSpec};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::targets::push_unique_id;

pub(crate) const ATMO_TONEMAP_AUTO_TAG: &str = "atmo_tonemap_auto";
pub(crate) const ATMO_SOUNDSCAPE_TAG: &str = "atmo_soundscape";
pub(crate) const ATMO_ACCENT_LIGHT_TAG: &str = "atmo_accent_light";
pub(crate) const WEATHER_63B_TAG: &str = "weather_63b";
pub(crate) const ROPE_CHAIN_63B_TAG: &str = "rope_chain_63b";
pub(crate) const TRACKTRAIN_63B_TAG: &str = "tracktrain_63b";

const SKYBOX_BLOCK_PREFIX: &str = "sky3d_";

pub(crate) fn exec_world_63b(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::Build3dSkyboxRing { config } => exec_build_skybox_ring(ctx, cmd_bytes, config),
        Command::ApplyAtmosphereFinish { config } => {
            exec_apply_atmosphere_finish(ctx, cmd_bytes, config)
        }
        Command::PlaceVisHelpers { config } => exec_place_vis_helpers(ctx, cmd_bytes, config),
        Command::ResizeMap { factor, lift_hu } => exec_resize_map(ctx, *factor, *lift_hu),
        Command::PlaceWorldFx { spec } => exec_place_world_fx(ctx, cmd_bytes, spec),
        _ => unreachable!("non-6.3b command routed to exec_world_63b"),
    }
}

fn exec_build_skybox_ring(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    config: &SkyboxRingConfig,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"build_3d_skybox_ring","config":{"sky_origin":[0,0,-4096],"ridge_scale":1.0,"ring_extent_factor":2.5,"include_abyss_cloud_sea":false,"include_skybox_fade":true,"include_skybox_trees":true,"fog_color":"185 204 226","ring_material":"omni_sky/skybox_forest_v1"}}"#;
    remove_blocks_matching(ctx, is_skybox_block);
    remove_entities_matching(ctx, |e| {
        has_tag(e, SKYBOX_RING_TAG_VAL) || e.classname.eq_ignore_ascii_case("sky_camera")
    });
    let out = build_3d_skybox_ring(ctx.map, config)
        .map_err(|msg| invalid("build_3d_skybox_ring", msg, EXP))?;
    let mut sub_idx = 0u32;
    let (b_tag, e_tag) = (SKYBOX_RING_TAG_VAL, SKYBOX_RING_TAG_VAL);
    insert_tagged_blocks(ctx, cmd_bytes, &mut sub_idx, out.blocks, b_tag);
    insert_tagged_entities(ctx, cmd_bytes, &mut sub_idx, out.entities, e_tag);
    Ok(())
}

fn exec_apply_atmosphere_finish(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    config: &AtmosphereFinishConfig,
) -> Result<(), CommandError> {
    let plan = plan_atmosphere_finish(ctx.map, config);
    let preserved_tonemap_name = ctx
        .map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_tonemap_controller"))
        .and_then(|e| prop_ci(e, "targetname"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let mut sub_idx = 0u32;

    for incoming in plan.entities_to_upsert {
        let is_tonemap_ctrl = incoming
            .classname
            .eq_ignore_ascii_case("env_tonemap_controller");
        let is_tonemap_auto = incoming.classname.eq_ignore_ascii_case("logic_auto");
        let existing_idx = if is_tonemap_auto {
            ctx.map.entities.iter().position(|e| {
                e.classname.eq_ignore_ascii_case("logic_auto")
                    && (has_tag(e, ATMO_TONEMAP_AUTO_TAG)
                        || e.name
                            .as_deref()
                            .is_some_and(|n| n.eq_ignore_ascii_case("atmo_tonemap_auto"))
                        || prop_ci(e, "targetname")
                            .is_some_and(|n| n.eq_ignore_ascii_case("atmo_tonemap_auto")))
            })
        } else {
            ctx.map
                .entities
                .iter()
                .position(|e| e.classname.eq_ignore_ascii_case(&incoming.classname))
        };

        if let Some(idx) = existing_idx {
            let target = &mut ctx.map.entities[idx];
            let before = target.clone();
            let preserve_origin = target.origin().is_some();
            for (k, v) in incoming.properties {
                if preserve_origin && k.eq_ignore_ascii_case("origin") {
                    continue;
                }
                if is_tonemap_ctrl
                    && preserved_tonemap_name.is_some()
                    && k.eq_ignore_ascii_case("targetname")
                {
                    continue;
                }
                set_prop_ci(&mut target.properties, &k, v);
            }
            if is_tonemap_auto {
                set_prop_ci(
                    &mut target.properties,
                    SKYBOX_RING_TAG_KEY,
                    ATMO_TONEMAP_AUTO_TAG.to_owned(),
                );
                let mut conns = incoming.connections;
                if let Some(ref tn) = preserved_tonemap_name {
                    for c in &mut conns {
                        c.target = tn.clone();
                    }
                }
                target.connections = conns;
            }
            if *target != before {
                push_unique_id(&mut ctx.outcome.modified_ids, target.id.clone());
            }
        } else {
            let mut ent = incoming;
            if is_tonemap_auto {
                set_prop_ci(
                    &mut ent.properties,
                    SKYBOX_RING_TAG_KEY,
                    ATMO_TONEMAP_AUTO_TAG.to_owned(),
                );
                if let Some(ref tn) = preserved_tonemap_name {
                    for c in &mut ent.connections {
                        c.target = tn.clone();
                    }
                }
            }
            ent.id = ctx.next_id('e', cmd_bytes, sub_idx);
            sub_idx = sub_idx.saturating_add(1);
            ctx.outcome.created_ids.push(ent.id.clone());
            ctx.map.entities.push(ent);
        }
    }

    remove_entities_matching(ctx, |e| {
        has_tag(e, ATMO_SOUNDSCAPE_TAG) || has_tag(e, ATMO_ACCENT_LIGHT_TAG)
    });
    insert_tagged_entities(
        ctx,
        cmd_bytes,
        &mut sub_idx,
        plan.soundscapes,
        ATMO_SOUNDSCAPE_TAG,
    );
    insert_tagged_entities(
        ctx,
        cmd_bytes,
        &mut sub_idx,
        plan.accent_lights,
        ATMO_ACCENT_LIGHT_TAG,
    );

    let mut world_changed = false;
    for (k, v) in plan.world_properties {
        if ctx.map.world_properties.get(&k) != Some(&v) {
            ctx.map.world_properties.insert(k, v);
            world_changed = true;
        }
    }
    if world_changed {
        push_unique_id(&mut ctx.outcome.modified_ids, "world".to_owned());
    }
    Ok(())
}

fn exec_place_vis_helpers(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    config: &VisHelperConfig,
) -> Result<(), CommandError> {
    remove_blocks_matching(ctx, is_vis_helper_block);
    remove_entities_matching(ctx, |e| has_tag(e, VIS_HELPER_TAG));

    let plan = plan_vis_helpers(ctx.map, config);
    let mut sub_idx = 0u32;
    let mut blocks = plan.mountain_cores;
    blocks.extend(plan.hint_plane);
    insert_tagged_blocks(ctx, cmd_bytes, &mut sub_idx, blocks, VIS_HELPER_TAG);
    insert_tagged_entities(
        ctx,
        cmd_bytes,
        &mut sub_idx,
        plan.visclusters,
        VIS_HELPER_TAG,
    );
    Ok(())
}

fn exec_resize_map(
    ctx: &mut ExecContext<'_>,
    factor: f64,
    lift_hu: f64,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"resize_map","factor":0.8,"lift_hu":0}"#;
    let error = |msg| invalid("resize_map", msg, EXP);
    if factor != 1.0 {
        *ctx.map = resize_map(ctx.map, factor).map_err(error)?;
    }
    if lift_hu != 0.0 {
        *ctx.map = lift_map(ctx.map, lift_hu).map_err(error)?;
    }
    let ids = ctx.map.blocks.iter().map(|b| &b.id);
    let ids = ids.chain(ctx.map.entities.iter().map(|e| &e.id));
    ctx.outcome.modified_ids.extend(ids.cloned());
    Ok(())
}

fn exec_place_world_fx(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &WorldFxSpec,
) -> Result<(), CommandError> {
    let mut sub_idx = 0u32;
    match spec {
        WorldFxSpec::Weather(weather) => exec_weather(ctx, cmd_bytes, &mut sub_idx, weather),
        WorldFxSpec::RopeChain(rope) => exec_rope_chain(ctx, cmd_bytes, &mut sub_idx, rope),
        WorldFxSpec::Tracktrain(train) => exec_tracktrain(ctx, cmd_bytes, &mut sub_idx, train),
    }
}

fn exec_weather(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    spec: &WeatherSpec,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"place_world_fx","spec":{"kind":"weather","weather":"snow","name":"weather_main","density":65,"cell_size_hu":256.0,"sky_padding_hu":64.0}}"#;
    remove_entities_matching(ctx, |e| has_tag(e, WEATHER_63B_TAG));
    let out = build_roof_aware_weather(ctx.map, spec)
        .map_err(|msg| invalid("place_world_fx", msg, EXP))?;
    insert_tagged_entities(ctx, cmd_bytes, sub_idx, out.entities, WEATHER_63B_TAG);
    Ok(())
}

fn exec_rope_chain(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    spec: &RopeChainSpec,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"place_world_fx","spec":{"kind":"rope_chain","name_prefix":"rope","points":[[0,0,128],[256,0,128]],"slack":128.0,"width":2.0,"subdiv":2,"material":"cable/cable.vmt"}}"#;
    let used = collect_entity_names_lower(&ctx.map.entities);
    let mut unique = spec.clone();
    unique.name_prefix = unique_prefix(&used, &spec.name_prefix, "rope", |p| {
        (0..spec.points.len())
            .map(|i| format!("{p}_{i}"))
            .collect::<Vec<_>>()
    });
    let out = build_rope_chain(&unique).map_err(|msg| invalid("place_world_fx", msg, EXP))?;
    insert_tagged_entities(ctx, cmd_bytes, sub_idx, out.entities, ROPE_CHAIN_63B_TAG);
    Ok(())
}

fn exec_tracktrain(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    spec: &TracktrainSpec,
) -> Result<(), CommandError> {
    const EXP: &str = r#"{"cmd":"place_world_fx","spec":{"kind":"tracktrain","name_prefix":"train","points":[[0,0,64],[512,0,64]],"speed":240.0,"wheels":64.0,"orientation_type":1,"loop_route":true,"car_half_extents":[48,24,24],"material":"TOOLS/TOOLSNODRAW"}}"#;
    let used = collect_entity_names_lower(&ctx.map.entities);
    let mut unique = spec.clone();
    unique.name_prefix = unique_prefix(&used, &spec.name_prefix, "train", |p| {
        let mut names = Vec::with_capacity(spec.points.len() + 1);
        names.push(format!("{p}_train"));
        for i in 0..spec.points.len() {
            names.push(format!("{p}_track_{i}"));
        }
        names
    });
    let out = build_tracktrain_route(&unique).map_err(|msg| invalid("place_world_fx", msg, EXP))?;
    insert_tagged_entities(ctx, cmd_bytes, sub_idx, out.entities, TRACKTRAIN_63B_TAG);
    Ok(())
}

fn insert_tagged_blocks(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    blocks: Vec<Block>,
    tag_val: &str,
) {
    let map_hash = ctx.map_hash();
    for mut block in blocks {
        tag_block(&mut block, tag_val);
        block.id = ctx.next_id_with_hash('b', &map_hash, cmd_bytes, *sub_idx);
        *sub_idx = sub_idx.saturating_add(1);
        ctx.outcome.created_ids.push(block.id.clone());
        ctx.map.blocks.push(block);
    }
}

fn insert_tagged_entities(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    sub_idx: &mut u32,
    entities: Vec<Entity>,
    tag_val: &str,
) {
    let map_hash = ctx.map_hash();
    for mut ent in entities {
        set_prop_ci(&mut ent.properties, SKYBOX_RING_TAG_KEY, tag_val.to_owned());
        ent.id = ctx.next_id_with_hash('e', &map_hash, cmd_bytes, *sub_idx);
        *sub_idx = sub_idx.saturating_add(1);
        for blk in &mut ent.blocks {
            blk.id = ctx.next_id_with_hash('b', &map_hash, cmd_bytes, *sub_idx);
            *sub_idx = sub_idx.saturating_add(1);
        }
        ctx.outcome.created_ids.push(ent.id.clone());
        ctx.map.entities.push(ent);
    }
}

fn remove_blocks_matching(ctx: &mut ExecContext<'_>, pred: impl Fn(&Block) -> bool) {
    let mut kept = Vec::with_capacity(ctx.map.blocks.len());
    for blk in ctx.map.blocks.drain(..) {
        if pred(&blk) {
            push_unique_id(&mut ctx.outcome.deleted_ids, blk.id);
        } else {
            kept.push(blk);
        }
    }
    ctx.map.blocks = kept;
}

fn remove_entities_matching(ctx: &mut ExecContext<'_>, pred: impl Fn(&Entity) -> bool) {
    let mut kept = Vec::with_capacity(ctx.map.entities.len());
    for ent in ctx.map.entities.drain(..) {
        if pred(&ent) {
            push_unique_id(&mut ctx.outcome.deleted_ids, ent.id);
        } else {
            kept.push(ent);
        }
    }
    ctx.map.entities = kept;
}

fn tag_block(block: &mut Block, tag_val: &str) {
    let meta = block.editor_meta.get_or_insert_with(EditorMeta::default);
    meta.extra_properties
        .insert(SKYBOX_RING_TAG_KEY.to_owned(), tag_val.to_owned());
}

fn block_tag(block: &Block) -> Option<&str> {
    block
        .editor_meta
        .as_ref()
        .and_then(|m| m.extra_properties.get(SKYBOX_RING_TAG_KEY))
        .map(String::as_str)
}

fn is_skybox_block(b: &Block) -> bool {
    block_tag(b) == Some(SKYBOX_RING_TAG_VAL)
        || b.id.starts_with(SKYBOX_BLOCK_PREFIX)
        || b.name
            .as_deref()
            .is_some_and(|n| n.starts_with(SKYBOX_BLOCK_PREFIX))
}

fn is_vis_helper_block(b: &Block) -> bool {
    block_tag(b) == Some(VIS_HELPER_TAG)
        || b.id.starts_with(VIS_CORE_PREFIX)
        || b.id == VIS_HINT_PLANE_ID
        || b.name
            .as_deref()
            .is_some_and(|n| n.starts_with(VIS_CORE_PREFIX) || n == VIS_HINT_PLANE_ID)
}

fn has_tag(ent: &Entity, expected: &str) -> bool {
    prop_ci(ent, SKYBOX_RING_TAG_KEY) == Some(expected)
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn set_prop_ci(props: &mut std::collections::BTreeMap<String, String>, key: &str, value: String) {
    if let Some(existing) = props.keys().find(|k| k.eq_ignore_ascii_case(key)).cloned() {
        props.insert(existing, value);
    } else {
        props.insert(key.to_owned(), value);
    }
}

fn collect_entity_names_lower(entities: &[Entity]) -> BTreeSet<String> {
    let mut used = BTreeSet::new();
    for ent in entities {
        for raw in [ent.name.as_deref(), prop_ci(ent, "targetname")] {
            if let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) {
                used.insert(s.to_ascii_lowercase());
            }
        }
    }
    used
}

fn unique_prefix(
    used: &BTreeSet<String>,
    raw_prefix: &str,
    fallback: &str,
    expand: impl Fn(&str) -> Vec<String>,
) -> String {
    let base: String = raw_prefix
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let root = if base.is_empty() { fallback } else { &base };
    if expand(root)
        .iter()
        .all(|n| !used.contains(&n.to_ascii_lowercase()))
    {
        return root.to_owned();
    }
    for n in 2u32.. {
        let cand = format!("{root}_{n}");
        if expand(&cand)
            .iter()
            .all(|name| !used.contains(&name.to_ascii_lowercase()))
        {
            return cand;
        }
    }
    unreachable!("unbounded prefix search")
}
