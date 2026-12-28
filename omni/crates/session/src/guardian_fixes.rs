//! Extracted guardian auto-fix command planner so `guardian.rs` stays well below 450 lines.

use std::collections::{BTreeMap, BTreeSet};

use omni_checks::SuggestedFix;
use omni_commands::{
    BlockSpec, Command, OptimizeMapCmd, OptimizeMapOp, PositionSpec, SurfaceOpKind,
};
use omni_map::{
    Block, Entity, HILL_CORE_PREFIX, HILL_LIMIT_PREFIX, Map, TERRAIN_SEAL_NAME, VisHelperConfig,
    hidden_ground_in_the_way, plan_base_room, plan_boundary_wall, plan_hill_limits,
    safe_object_place,
};

use crate::error::SessionError;
use crate::guardian::{AutoFixSummary, run_checks_with_grid};
use crate::guardian_objects::{missing_object, nodraw_water_sides};
use crate::guardian_snap::{extend_starter_sky_walls_down_cmds, select_coherent_snap_targets};
use crate::session::Session;

pub fn apply_suggested_fixes_with_grid(
    session: &mut Session,
    target_players: u32,
    structural_grid_hu: u32,
    codes: Option<&[String]>,
) -> Result<AutoFixSummary, SessionError> {
    let report = run_checks_with_grid(session.map(), target_players, structural_grid_hu);
    let filter: Option<BTreeSet<&str>> =
        codes.map(|list| list.iter().map(String::as_str).collect());

    let map = session.map();
    let existing_entities: BTreeMap<&str, &Entity> =
        map.entities.iter().map(|e| (e.id.as_str(), e)).collect();
    let existing_entity_ids: BTreeSet<&str> = existing_entities.keys().copied().collect();
    let existing_blocks: BTreeMap<&str, &Block> =
        map.blocks.iter().map(|b| (b.id.as_str(), b)).collect();
    let mut existing_all_block_ids: BTreeSet<&str> = existing_blocks.keys().copied().collect();
    existing_all_block_ids.extend(
        map.entities
            .iter()
            .flat_map(|e| e.blocks.iter().map(|b| b.id.as_str())),
    );
    let (mut per_entity_sets, mut per_entity_removes, mut snap_block_grids) = (
        BTreeMap::<String, BTreeMap<String, String>>::new(),
        BTreeMap::<String, Vec<String>>::new(),
        BTreeMap::new(),
    );
    let (mut downgrade_block_ids, mut seal_block_ids) = (BTreeSet::new(), BTreeSet::new());
    let (mut detail_block_ids, mut restrict_roof_ids) = (BTreeSet::new(), BTreeSet::new());
    let (mut create_fog_farz, mut sync_camo_skin) = (None::<u32>, None::<u8>);
    let (mut add_boundary_wall, mut lower_hidden_ground) = (false, false);
    let (mut fill_hills, mut limit_hills, mut lift) = (false, false, None);
    let mut base_room = Vec::new();
    let (mut missing, mut hidden_faces) = (Vec::new(), Vec::new());
    let (mut bind_water_cubemaps, mut optimize_lightmaps_64p, mut fix_occluder_edges) =
        (false, false, false);
    let (mut applied_codes, mut skipped_codes) = (Vec::new(), Vec::new());

    for finding in &report.findings {
        if let Some(ref allow) = filter
            && !allow.contains(finding.code.as_str())
        {
            continue;
        }
        let Some(fix) = &finding.fix else {
            continue;
        };

        let ok = match fix {
            SuggestedFix::FixFogController { farz } => {
                let fog_ents: Vec<_> = map
                    .entities
                    .iter()
                    .filter(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
                    .collect();
                if fog_ents.is_empty() {
                    create_fog_farz = Some(create_fog_farz.map_or(*farz, |v| v.max(*farz)));
                } else {
                    let flags = |ent: &omni_map::Entity| {
                        let set = ent.properties.get("spawnflags");
                        set.and_then(|s| s.trim().parse::<u32>().ok()).unwrap_or(0)
                    };
                    let on = |ent: &omni_map::Entity| {
                        let set = ent.properties.get("fogenable");
                        flags(ent) & 1 == 1 && set.is_some_and(|v| v.trim() == "1")
                    };
                    let has_master = fog_ents.iter().any(|e| on(e));
                    for (i, ent) in fog_ents.into_iter().enumerate() {
                        let entry = per_entity_sets.entry(ent.id.clone()).or_default();
                        entry.insert("farz".to_owned(), farz.to_string());
                        if i == 0 && !has_master {
                            entry.insert("fogenable".to_owned(), "1".to_owned());
                            entry.insert("spawnflags".to_owned(), (flags(ent) | 1).to_string());
                        }
                    }
                }
                true
            }
            SuggestedFix::SyncSkyCameraFog => {
                let (fogstart, fogend) = fog_controller_distances(map);
                let cams: Vec<_> = map
                    .entities
                    .iter()
                    .filter(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
                    .collect();
                for cam in &cams {
                    let entry = per_entity_sets.entry(cam.id.clone()).or_default();
                    entry.insert("fogenable".to_owned(), "1".to_owned());
                    entry.insert("fogstart".to_owned(), fogstart.clone());
                    entry.insert("fogend".to_owned(), fogend.clone());
                }
                !cams.is_empty()
            }
            SuggestedFix::SetEntityProperty {
                entity_ids,
                key,
                value,
            } => set_entity_props(
                entity_ids,
                &existing_entity_ids,
                &mut per_entity_sets,
                &[(key.clone(), value.clone())],
            ),
            SuggestedFix::SetEntityProperties {
                entity_ids,
                properties,
            } => set_entity_props(
                entity_ids,
                &existing_entity_ids,
                &mut per_entity_sets,
                properties,
            ),
            SuggestedFix::SnapBlocksToGrid { block_ids, grid_hu } => {
                let mut touched = false;
                for bid in block_ids.iter().filter(|_| *grid_hu > 0) {
                    if existing_blocks.contains_key(bid.as_str()) {
                        snap_block_grids.entry(bid.clone()).or_insert(*grid_hu);
                        touched = true;
                    }
                }
                touched
            }
            SuggestedFix::ConvertBrushToFuncDetail { block_ids } => {
                collect_blocks(block_ids, &existing_blocks, &mut detail_block_ids)
            }
            SuggestedFix::DowngradeDisplacementPower { block_ids } => {
                collect_blocks(block_ids, &existing_blocks, &mut downgrade_block_ids)
            }
            SuggestedFix::SealDisplacementBacksides { block_ids } => {
                collect_blocks(block_ids, &existing_blocks, &mut seal_block_ids)
            }
            SuggestedFix::BindWaterCubemaps => {
                bind_water_cubemaps = true;
                true
            }
            SuggestedFix::OptimizeLightmaps64p => {
                optimize_lightmaps_64p = true;
                true
            }
            SuggestedFix::RenameEntityKey {
                entity_ids,
                old_key,
                new_key,
            } => rename_entity_key(
                entity_ids,
                &existing_entities,
                old_key,
                new_key,
                &mut per_entity_sets,
                &mut per_entity_removes,
            ),
            SuggestedFix::RestrictBuildableRoofs { block_ids } => {
                let mut touched = false;
                for bid in block_ids
                    .iter()
                    .filter(|id| existing_all_block_ids.contains(id.as_str()))
                {
                    restrict_roof_ids.insert(bid.clone());
                    touched = true;
                }
                touched
            }
            SuggestedFix::SyncBiomeCamoSkin { skin } => {
                if *skin <= 6 {
                    sync_camo_skin.get_or_insert(*skin);
                    true
                } else {
                    false
                }
            }
            SuggestedFix::AddBoundaryWall => {
                add_boundary_wall = true;
                true
            }
            SuggestedFix::LiftMap { .. } if filter.is_none() => continue,
            SuggestedFix::LiftMap { lift_hu } => {
                lift = Some(f64::from(*lift_hu));
                true
            }
            // This moves earth, so it only happens when asked for.
            SuggestedFix::MakeBaseRoom if filter.is_none() => continue,
            SuggestedFix::MakeBaseRoom => {
                if base_room.is_empty() {
                    base_room = base_room_commands(map);
                }
                !base_room.is_empty()
            }
            SuggestedFix::LimitHills => {
                limit_hills = true;
                true
            }
            SuggestedFix::FillHills => {
                fill_hills = true;
                true
            }
            SuggestedFix::LowerHiddenGround => {
                lower_hidden_ground = true;
                true
            }
            SuggestedFix::FixOccluderEdges => {
                fix_occluder_edges = true;
                true
            }
            SuggestedFix::AddMissingEntityHint { classname, .. } => {
                let new = missing_object(classname);
                let ok = new.is_some();
                missing.extend(new);
                ok
            }
            SuggestedFix::HideFlagZones { entity_ids } => {
                let zones = map.entities.iter().filter(|e| entity_ids.contains(&e.id));
                hidden_faces.extend(zones.flat_map(|e| &e.blocks).map(|b| Command::Texture {
                    target: b.id.clone(),
                    material: "TOOLS/TOOLSNODRAW".to_owned(),
                    face: None,
                    u_offset: None,
                    v_offset: None,
                    u_scale: None,
                    v_scale: None,
                    rotation: None,
                }));
                true
            }
            SuggestedFix::NodrawWaterSides { block_ids } => {
                hidden_faces.extend(nodraw_water_sides(map, block_ids));
                true
            }
        };
        push_unique(
            if ok {
                &mut applied_codes
            } else {
                &mut skipped_codes
            },
            &finding.code,
        );
    }

    let mut commands = missing;
    commands.extend(hidden_faces);
    if let Some(farz) = create_fog_farz {
        let place = safe_object_place(map).unwrap_or(glam::DVec3::new(0.0, 0.0, 128.0));
        let props = BTreeMap::from([
            ("fogenable".to_owned(), "1".to_owned()),
            ("spawnflags".to_owned(), "1".to_owned()),
            ("farz".to_owned(), farz.to_string()),
            ("fogstart".to_owned(), "4096".to_owned()),
            ("fogend".to_owned(), "24576".to_owned()),
            ("fogcolor".to_owned(), "180 198 220".to_owned()),
        ]);
        commands.push(Command::Object {
            name: None,
            classname: "env_fog_controller".to_owned(),
            origin: Some(PositionSpec::absolute(place.x, place.y, place.z)),
            properties: props,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        });
    }

    let entity_targets: BTreeSet<String> = per_entity_sets
        .keys()
        .chain(per_entity_removes.keys())
        .cloned()
        .collect();
    for target in entity_targets {
        let properties = per_entity_sets.remove(&target).unwrap_or_default();
        let remove = per_entity_removes.remove(&target).unwrap_or_default();
        if !properties.is_empty() || !remove.is_empty() {
            commands.push(Command::Set {
                target,
                properties,
                remove,
            });
        }
    }

    let mut new_blocks = Vec::new();
    if lower_hidden_ground {
        let is_core = |id: &String| {
            let mut blocks = session.map().blocks.iter().filter(|b| b.id == *id);
            blocks.any(|b| {
                b.name
                    .as_deref()
                    .is_some_and(|n| n.starts_with(HILL_CORE_PREFIX))
            })
        };
        let (cores, ground): (Vec<_>, Vec<_>) = hidden_ground_in_the_way(session.map())
            .into_iter()
            .partition(|(id, _)| is_core(id));
        fill_hills |= !cores.is_empty();
        let (ids, replacements): (Vec<_>, Vec<_>) = ground.into_iter().unzip();
        let lowered_seal_min_z = replacements
            .iter()
            .flatten()
            .filter(|b| b.name.as_deref() == Some(TERRAIN_SEAL_NAME))
            .filter_map(|b| b.bounds().ok().map(|bb| bb.min.z))
            .fold(f64::INFINITY, f64::min);
        commands.extend(ids.into_iter().map(|target| Command::Delete { target }));
        new_blocks.extend(replacements.into_iter().flatten());
        if lowered_seal_min_z.is_finite() {
            commands.extend(extend_starter_sky_walls_down_cmds(
                session.map(),
                lowered_seal_min_z,
            ));
        }
    }
    if fill_hills {
        commands.push(Command::PlaceVisHelpers {
            config: VisHelperConfig::default(),
        });
    }
    if limit_hills {
        let limits = plan_hill_limits(session.map());
        let old = session.map().blocks.iter().filter(|b| {
            let name = b.name.as_deref();
            name.is_some_and(|n| n.starts_with(HILL_LIMIT_PREFIX))
        });
        commands.extend(old.map(|b| Command::Delete {
            target: b.id.clone(),
        }));
        new_blocks.extend(limits.clip);
        commands.extend(limits.no_build.map(|entity| {
            Command::Object {
                name: entity.name,
                classname: entity.classname,
                origin: None,
                properties: entity.properties,
                blocks: entity
                    .blocks
                    .into_iter()
                    .map(|b| BlockSpec::Faces { faces: b.faces })
                    .collect(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            }
        }));
    }
    if add_boundary_wall {
        new_blocks.extend(plan_boundary_wall(session.map()));
    }
    commands.extend(new_blocks.into_iter().map(|b| Command::Block {
        name: b.name,
        shape: BlockSpec::Faces { faces: b.faces },
    }));

    let coherent_snaps =
        select_coherent_snap_targets(session.map(), &snap_block_grids, &detail_block_ids);
    let all_handled_by_detail = snap_block_grids
        .keys()
        .all(|bid| detail_block_ids.contains(bid));
    if coherent_snaps.is_empty() && !snap_block_grids.is_empty() && !all_handled_by_detail {
        applied_codes.retain(|c| c != "structural_off_grid");
        push_unique(&mut skipped_codes, "structural_off_grid");
    }
    for (bid, grid_hu) in coherent_snaps {
        commands.push(Command::SnapVertices {
            target: bid,
            grid_hu: Some(f64::from(grid_hu)),
            weld_tolerance: None,
            weld_to: None,
            vertices: Vec::new(),
        });
    }
    if !downgrade_block_ids.is_empty() {
        commands.push(Command::DowngradeDisplacementPower {
            targets: downgrade_block_ids.into_iter().collect(),
        });
    }
    if !seal_block_ids.is_empty() {
        commands.push(Command::SealDisplacementBacksides {
            targets: seal_block_ids.into_iter().collect(),
            thickness_hu: 32.0,
            margin_hu: 16.0,
        });
    }
    if bind_water_cubemaps {
        commands.push(Command::BindWaterCubemaps);
    }

    for bid in detail_block_ids {
        commands.push(Command::Object {
            name: None,
            classname: "func_detail".to_owned(),
            origin: None,
            properties: BTreeMap::new(),
            blocks: Vec::new(),
            block_ids: vec![bid],
            connections: Vec::new(),
        });
    }
    if !restrict_roof_ids.is_empty() {
        commands.push(Command::RestrictBuildableRoofs {
            block_ids: restrict_roof_ids.into_iter().collect(),
            height_hu: 192.0,
        });
    }
    if let Some(skin) = sync_camo_skin {
        commands.push(Command::SyncBiomeCamoSkin { skin });
    }
    if optimize_lightmaps_64p {
        commands.push(Command::SurfaceOp {
            op: SurfaceOpKind::OptimizeLightmaps64p,
        });
    }
    if fix_occluder_edges {
        commands.push(Command::OptimizeMap(Box::new(OptimizeMapCmd {
            op: OptimizeMapOp::FixOccluderEdges,
        })));
    }
    commands.extend(base_room);
    if let Some(lift_hu) = lift {
        commands.push(Command::ResizeMap {
            factor: 1.0,
            lift_hu,
        });
    }

    let commands_run = commands.len();
    let undo_depth = if commands.is_empty() {
        session.history().undo_len()
    } else {
        session.apply(&commands)?.undo_depth
    };
    Ok(AutoFixSummary {
        applied_codes,
        skipped_codes,
        commands_run,
        undo_depth,
    })
}

/// Moves objects first: the ground then takes along whatever stands on it.
fn base_room_commands(map: &Map) -> Vec<Command> {
    let ctx = crate::asset_global::global_asset_catalog().build_check_context_for_map(map);
    let plan = plan_base_room(map, &ctx);
    let moves = plan.moves.into_iter().map(|(target, to)| Command::Move {
        target,
        delta: None,
        to: Some(PositionSpec::Absolute(to.to_array())),
        texture_lock: false,
    });
    let strokes = plan
        .strokes
        .into_iter()
        .map(|stroke| Command::SculptDisplacement {
            stroke,
            auto_stitch: true,
            reground_entities: true,
        });
    moves.chain(strokes).collect()
}

fn fog_controller_distances(map: &Map) -> (String, String) {
    let props = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
        .map(|e| &e.properties)
        .min_by_key(|p| p.get("spawnflags").is_none_or(|v| v.trim() != "1")); // the master, else the first
    let get = |k: &str, def: &str| {
        props
            .and_then(|p| p.get(k))
            .cloned()
            .unwrap_or_else(|| def.to_owned())
    };
    (get("fogstart", "4096"), get("fogend", "24576"))
}

fn set_entity_props(
    ids: &[String],
    existing: &BTreeSet<&str>,
    out: &mut BTreeMap<String, BTreeMap<String, String>>,
    props: &[(String, String)],
) -> bool {
    let mut touched = false;
    for eid in ids.iter().filter(|id| existing.contains(id.as_str())) {
        let entry = out.entry(eid.clone()).or_default();
        for (k, v) in props {
            entry.insert(k.clone(), v.clone());
        }
        touched = true;
    }
    touched
}

fn rename_entity_key(
    ids: &[String],
    existing: &BTreeMap<&str, &Entity>,
    old_key: &str,
    new_key: &str,
    sets: &mut BTreeMap<String, BTreeMap<String, String>>,
    removes: &mut BTreeMap<String, Vec<String>>,
) -> bool {
    let mut touched = false;
    for eid in ids {
        let Some(ent) = existing.get(eid.as_str()) else {
            continue;
        };
        let matches: Vec<(&str, &str)> = ent
            .properties
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(old_key))
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let Some(&(_, first_val)) = matches.first() else {
            continue;
        };
        let has_new_already = ent
            .properties
            .keys()
            .any(|k| k.eq_ignore_ascii_case(new_key) && !k.eq_ignore_ascii_case(old_key));
        let entry = sets.entry(eid.clone()).or_default();
        if !has_new_already && !entry.contains_key(new_key) {
            entry.insert(new_key.to_owned(), first_val.to_owned());
        }
        let rem = removes.entry(eid.clone()).or_default();
        for (exact_old, _) in matches {
            if exact_old != new_key && !rem.iter().any(|r| r == exact_old) {
                rem.push(exact_old.to_owned());
            }
        }
        touched = true;
    }
    touched
}

fn collect_blocks(
    ids: &[String],
    existing: &BTreeMap<&str, &Block>,
    out: &mut BTreeSet<String>,
) -> bool {
    let mut touched = false;
    for bid in ids.iter().filter(|id| existing.contains_key(id.as_str())) {
        out.insert(bid.clone());
        touched = true;
    }
    touched
}

fn push_unique(list: &mut Vec<String>, item: &str) {
    if !list.iter().any(|existing| existing == item) {
        list.push(item.to_owned());
    }
}
