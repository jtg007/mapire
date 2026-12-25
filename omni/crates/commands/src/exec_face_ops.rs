use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{
    Block, Face, JustifyMode, Map, NodrawBlockRole, ReconstructedBlock, UvAlignMode, align_face_uv,
    apply_hotspot_uv, auto_smooth_blocks, default_trim_hotspot_layout, justify_faces,
    nodraw_hidden_faces_scoped, optimize_lightmaps_64p, optimize_lightmaps_with_preset,
    rotate_face_uv, rotate_face_uv_preserve, wrap_face_uv_edge,
};

use crate::command::{FaceRef, FaceSelector, SurfaceOpKind};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_shape::matching_face_indices;
use crate::targets::{
    parse_cardinal_dir, push_unique_id, resolve_mutable_targets, validate_optional_finite,
    validate_optional_nonzero,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BlockSlot {
    World(usize),
    EntityChild(usize, usize),
}

fn block_at(map: &Map, slot: BlockSlot) -> &Block {
    match slot {
        BlockSlot::World(bidx) => &map.blocks[bidx],
        BlockSlot::EntityChild(eidx, bidx) => &map.entities[eidx].blocks[bidx],
    }
}

fn block_at_mut(map: &mut Map, slot: BlockSlot) -> &mut Block {
    match slot {
        BlockSlot::World(bidx) => &mut map.blocks[bidx],
        BlockSlot::EntityChild(eidx, bidx) => &mut map.entities[eidx].blocks[bidx],
    }
}

fn record_modified_slot(map: &Map, slot: BlockSlot, modified_ids: &mut Vec<String>) {
    let id = match slot {
        BlockSlot::World(bidx) => map.blocks[bidx].id.clone(),
        BlockSlot::EntityChild(eidx, _) => map.entities[eidx].id.clone(),
    };
    push_unique_id(modified_ids, id);
}

#[derive(Default)]
pub(crate) struct FaceEditParams<'a> {
    pub material: Option<&'a str>,
    pub u_scale: Option<f64>,
    pub v_scale: Option<f64>,
    pub u_offset: Option<f64>,
    pub v_offset: Option<f64>,
    pub rotation: Option<f64>,
    pub align: Option<UvAlignMode>,
    pub justify: Option<JustifyMode>,
    pub treat_as_one: bool,
    pub lightmap_scale: Option<u32>,
    pub smoothing_groups: Option<u32>,
    pub hotspot: bool,
    pub tex_size: Option<[u32; 2]>,
}

pub(crate) fn exec_face_edit(
    ctx: &mut ExecContext<'_>,
    targets: &[FaceRef],
    params: FaceEditParams<'_>,
) -> Result<(), CommandError> {
    if targets.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "face_edit",
            message: "targets must be non-empty".to_string(),
            expected: r#"{"cmd": "face_edit", "targets": [{"target": "b-xxxxx", "face": "top"}], "u_scale": 0.25}"#,
        });
    }
    let mat = match params.material {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(CommandError::InvalidArgument {
                    command: "face_edit",
                    message: "material cannot be blank".to_string(),
                    expected: r#"{"cmd": "face_edit", "targets": [...], "material": "CONCRETE/FLOOR01"}"#,
                });
            }
            Some(trimmed)
        }
        None => None,
    };
    validate_optional_finite(params.u_offset, "u_offset")?;
    validate_optional_finite(params.v_offset, "v_offset")?;
    validate_optional_finite(params.rotation, "rotation")?;
    validate_optional_nonzero(params.u_scale, "u_scale")?;
    validate_optional_nonzero(params.v_scale, "v_scale")?;
    let [tw, th] = params.tex_size.unwrap_or([256, 256]);
    if tw == 0 || th == 0 {
        return Err(CommandError::InvalidArgument {
            command: "face_edit",
            message: "tex_size width and height must be > 0".to_string(),
            expected: r#"{"cmd": "face_edit", "targets": [...], "tex_size": [256, 256]}"#,
        });
    }
    let tex_dims = [f64::from(tw), f64::from(th)];

    let resolved = resolve_face_refs(ctx.map, targets, "face_edit")?;
    if resolved.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "face_edit",
            message: "no brush faces matched the provided targets".to_string(),
            expected: r#"{"cmd": "face_edit", "targets": [{"target": "b-xxxxx", "face": 0}]}"#,
        });
    }

    // Steps 1–4: material -> align -> rotation -> explicit UV scale/offset.
    for &(slot, fidx) in &resolved {
        let face = &mut block_at_mut(ctx.map, slot).faces[fidx];
        if let Some(m) = mat {
            face.material = m.to_string();
        }
        if let Some(mode) = params.align {
            align_face_uv(face, mode);
        }
        if let Some(deg) = params.rotation {
            match params.align {
                Some(align_mode) => rotate_face_uv(face, deg, align_mode == UvAlignMode::Face),
                None => rotate_face_uv_preserve(face, deg),
            }
        }
        if let Some(su) = params.u_scale {
            face.u_axis.scale = su;
        }
        if let Some(sv) = params.v_scale {
            face.v_axis.scale = sv;
        }
        if let Some(ou) = params.u_offset {
            face.u_axis.offset = ou;
        }
        if let Some(ov) = params.v_offset {
            face.v_axis.offset = ov;
        }
    }

    // Reconstruct touched blocks once when justify or hotspot requires vertex bounds.
    let reconstructed = if params.justify.is_some() || params.hotspot {
        let mut cache: BTreeMap<BlockSlot, ReconstructedBlock> = BTreeMap::new();
        for &(slot, _) in &resolved {
            if let std::collections::btree_map::Entry::Vacant(e) = cache.entry(slot) {
                let rec = block_at(ctx.map, slot).reconstruct()?;
                e.insert(rec);
            }
        }
        Some(cache)
    } else {
        None
    };

    // Step 5: justify (honoring treat_as_one across all selected faces).
    if let Some(mode) = params.justify {
        let cache = reconstructed.as_ref().expect("built above");
        let mut scratch: Vec<(Face, Vec<DVec3>)> = resolved
            .iter()
            .filter_map(|&(slot, fidx)| {
                let rf = cache[&slot].faces.iter().find(|f| f.face_index == fidx)?;
                Some((
                    block_at(ctx.map, slot).faces[fidx].clone(),
                    rf.vertices.clone(),
                ))
            })
            .collect();
        let mut refs: Vec<(&mut Face, &[DVec3])> =
            scratch.iter_mut().map(|(f, v)| (f, v.as_slice())).collect();
        justify_faces(&mut refs, mode, params.treat_as_one, tex_dims);

        let mut iter = scratch.into_iter();
        for &(slot, fidx) in &resolved {
            let has_rf = cache[&slot].faces.iter().any(|f| f.face_index == fidx);
            if has_rf && let Some((updated, _)) = iter.next() {
                block_at_mut(ctx.map, slot).faces[fidx] = updated;
            }
        }
    }

    // Step 6: hotspot UV assignment using the default trim hotspot atlas layout.
    if params.hotspot {
        let cache = reconstructed.as_ref().expect("built above");
        let layout = default_trim_hotspot_layout();
        for &(slot, fidx) in &resolved {
            if let Some(rf) = cache[&slot].faces.iter().find(|f| f.face_index == fidx) {
                let face = &mut block_at_mut(ctx.map, slot).faces[fidx];
                let _ = apply_hotspot_uv(face, &rf.vertices, &layout, tex_dims);
            }
        }
    }

    // Steps 7–8: lightmap_scale (>= 1) -> smoothing_groups bitmask.
    for &(slot, fidx) in &resolved {
        let face = &mut block_at_mut(ctx.map, slot).faces[fidx];
        if let Some(lm) = params.lightmap_scale {
            face.lightmap_scale = lm.max(1);
        }
        if let Some(mask) = params.smoothing_groups {
            face.smoothing_groups = mask;
        }
        record_modified_slot(ctx.map, slot, &mut ctx.outcome.modified_ids);
    }

    Ok(())
}

pub(crate) fn exec_wrap_face_uv(
    ctx: &mut ExecContext<'_>,
    source: &FaceRef,
    target: &FaceRef,
    planar: bool,
) -> Result<(), CommandError> {
    let src_faces = resolve_face_refs(ctx.map, std::slice::from_ref(source), "wrap_face_uv")?;
    let Some(&(src_slot, src_fidx)) = src_faces.first() else {
        return Err(CommandError::InvalidArgument {
            command: "wrap_face_uv",
            message: format!("source `{}` matched no brush faces", source.target),
            expected: r#"{"cmd": "wrap_face_uv", "source": {"target": "b-src", "face": "north"}, "target": {"target": "b-dst", "face": "east"}}"#,
        });
    };
    let src_face = block_at(ctx.map, src_slot).faces[src_fidx].clone();

    let dst_faces = resolve_face_refs(ctx.map, std::slice::from_ref(target), "wrap_face_uv")?;
    if dst_faces.is_empty() {
        return Err(CommandError::InvalidArgument {
            command: "wrap_face_uv",
            message: format!("target `{}` matched no brush faces", target.target),
            expected: r#"{"cmd": "wrap_face_uv", "source": {"target": "b-src", "face": "north"}, "target": {"target": "b-dst", "face": "east"}}"#,
        });
    }

    for &(dst_slot, dst_fidx) in &dst_faces {
        let dst_face = &mut block_at_mut(ctx.map, dst_slot).faces[dst_fidx];
        wrap_face_uv_edge(&src_face, dst_face, None, planar)?;
        record_modified_slot(ctx.map, dst_slot, &mut ctx.outcome.modified_ids);
    }
    Ok(())
}

pub(crate) fn exec_surface_op(
    ctx: &mut ExecContext<'_>,
    op: &SurfaceOpKind,
) -> Result<(), CommandError> {
    match op {
        SurfaceOpKind::AutoSmooth {
            targets,
            max_angle_deg,
        } => {
            if !max_angle_deg.is_finite() || *max_angle_deg < 0.0 {
                return Err(CommandError::InvalidArgument {
                    command: "surface_op",
                    message: "max_angle_deg must be finite and >= 0".to_string(),
                    expected: r#"{"cmd": "surface_op", "op": "auto_smooth", "max_angle_deg": 45}"#,
                });
            }
            let slots = resolve_block_slots(ctx.map, targets, true)?;
            let before: Vec<Vec<u32>> = slots
                .iter()
                .map(|&s| {
                    block_at(ctx.map, s)
                        .faces
                        .iter()
                        .map(|f| f.smoothing_groups)
                        .collect()
                })
                .collect();
            let mut blocks: Vec<Block> = slots
                .iter()
                .map(|&s| block_at(ctx.map, s).clone())
                .collect();
            let _ = auto_smooth_blocks(&mut blocks, *max_angle_deg);

            for ((slot, prev), updated) in slots.into_iter().zip(before).zip(blocks) {
                let mut changed = false;
                let dst = block_at_mut(ctx.map, slot);
                for (face, (old_g, new_f)) in dst
                    .faces
                    .iter_mut()
                    .zip(prev.into_iter().zip(updated.faces))
                {
                    if new_f.smoothing_groups != old_g {
                        face.smoothing_groups = new_f.smoothing_groups;
                        changed = true;
                    }
                }
                if changed {
                    record_modified_slot(ctx.map, slot, &mut ctx.outcome.modified_ids);
                }
            }
            Ok(())
        }
        SurfaceOpKind::OptimizeLightmaps64p => {
            let slots = resolve_block_slots(ctx.map, &[], true)?;
            let before: Vec<Vec<u32>> = slots
                .iter()
                .map(|&s| {
                    block_at(ctx.map, s)
                        .faces
                        .iter()
                        .map(|f| f.lightmap_scale)
                        .collect()
                })
                .collect();
            let _ = optimize_lightmaps_64p(ctx.map);
            for (slot, prev) in slots.into_iter().zip(before) {
                let changed = block_at(ctx.map, slot)
                    .faces
                    .iter()
                    .zip(prev)
                    .any(|(f, old_lm)| f.lightmap_scale != old_lm);
                if changed {
                    record_modified_slot(ctx.map, slot, &mut ctx.outcome.modified_ids);
                }
            }
            Ok(())
        }
        SurfaceOpKind::OptimizeLightmapsPreset { preset } => {
            let slots = resolve_block_slots(ctx.map, &[], true)?;
            let before: Vec<Vec<u32>> = slots
                .iter()
                .map(|&s| {
                    block_at(ctx.map, s)
                        .faces
                        .iter()
                        .map(|f| f.lightmap_scale)
                        .collect()
                })
                .collect();
            let _ = optimize_lightmaps_with_preset(ctx.map, *preset);
            for (slot, prev) in slots.into_iter().zip(before) {
                let changed = block_at(ctx.map, slot)
                    .faces
                    .iter()
                    .zip(prev)
                    .any(|(f, old_lm)| f.lightmap_scale != old_lm);
                if changed {
                    record_modified_slot(ctx.map, slot, &mut ctx.outcome.modified_ids);
                }
            }
            Ok(())
        }
        SurfaceOpKind::NodrawHiddenFaces { targets } => {
            let slots = resolve_block_slots(ctx.map, targets, false)?;
            let before: Vec<Vec<String>> = slots
                .iter()
                .map(|&s| {
                    block_at(ctx.map, s)
                        .faces
                        .iter()
                        .map(|f| f.material.clone())
                        .collect()
                })
                .collect();
            let mut blocks: Vec<Block> = slots
                .iter()
                .map(|&s| block_at(ctx.map, s).clone())
                .collect();
            let roles: Vec<NodrawBlockRole> = slots
                .iter()
                .map(|&s| match s {
                    BlockSlot::World(_) => NodrawBlockRole::World,
                    BlockSlot::EntityChild(eidx, _)
                        if ctx.map.entities[eidx]
                            .classname
                            .eq_ignore_ascii_case("func_detail") =>
                    {
                        NodrawBlockRole::StaticDetail
                    }
                    BlockSlot::EntityChild(_, _) => NodrawBlockRole::DynamicEntity,
                })
                .collect();
            let _ = nodraw_hidden_faces_scoped(&mut blocks, &roles);
            for ((slot, prev), updated) in slots.into_iter().zip(before).zip(blocks) {
                let mut changed = false;
                let dst = block_at_mut(ctx.map, slot);
                for (face, (old_m, new_f)) in dst
                    .faces
                    .iter_mut()
                    .zip(prev.into_iter().zip(updated.faces))
                {
                    if new_f.material != old_m {
                        face.material = new_f.material;
                        changed = true;
                    }
                }
                if changed {
                    record_modified_slot(ctx.map, slot, &mut ctx.outcome.modified_ids);
                }
            }
            Ok(())
        }
        SurfaceOpKind::ReplaceMaterial {
            find,
            replace,
            targets,
            exact,
        } => {
            if find.trim().is_empty() || replace.trim().is_empty() {
                return Err(CommandError::InvalidArgument {
                    command: "surface_op",
                    message: "find and replace materials must be non-empty".to_string(),
                    expected: r#"{"cmd": "surface_op", "op": "replace_material", "find": "DEV/", "replace": "CONCRETE/FLOOR01"}"#,
                });
            }
            let find_trimmed = find.trim();
            let find_lower = find_trimmed.to_ascii_lowercase();
            let replace_trimmed = replace.trim();
            let slots = resolve_block_slots(ctx.map, targets, true)?;
            for slot in slots {
                let mut changed = false;
                for face in &mut block_at_mut(ctx.map, slot).faces {
                    let matches = if *exact {
                        face.material.eq_ignore_ascii_case(find_trimmed)
                    } else {
                        face.material.to_ascii_lowercase().contains(&find_lower)
                    };
                    if matches && face.material != replace_trimmed {
                        face.material = replace_trimmed.to_string();
                        changed = true;
                    }
                }
                if changed {
                    record_modified_slot(ctx.map, slot, &mut ctx.outcome.modified_ids);
                }
            }
            Ok(())
        }
    }
}

fn resolve_face_refs(
    map: &Map,
    refs: &[FaceRef],
    command: &'static str,
) -> Result<Vec<(BlockSlot, usize)>, CommandError> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for fref in refs {
        let cardinal_dir = match &fref.face {
            Some(FaceSelector::Cardinal(name)) => Some(parse_cardinal_dir(name)?),
            _ => None,
        };
        let sel = resolve_mutable_targets(map, &fref.target)?;
        let mut slots = Vec::new();
        for bidx in sel.block_indices {
            slots.push(BlockSlot::World(bidx));
        }
        for eidx in sel.entity_indices {
            for bidx in 0..map.entities[eidx].blocks.len() {
                slots.push(BlockSlot::EntityChild(eidx, bidx));
            }
        }
        for (eidx, bidx) in sel.entity_blocks {
            slots.push(BlockSlot::EntityChild(eidx, bidx));
        }
        let mut matched_ref = 0usize;
        for slot in slots {
            let block = block_at(map, slot);
            for fidx in matching_face_indices(block, fref.face.as_ref(), cardinal_dir) {
                matched_ref += 1;
                if seen.insert((slot, fidx)) {
                    out.push((slot, fidx));
                }
            }
        }
        if matched_ref == 0 {
            return Err(CommandError::InvalidArgument {
                command,
                message: format!("target `{}` matched no brush faces", fref.target),
                expected: r#"{"target": "b-xxxxx", "face": 0 | "top"}"#,
            });
        }
    }
    Ok(out)
}

fn resolve_block_slots(
    map: &Map,
    targets: &[String],
    include_entities_when_empty: bool,
) -> Result<Vec<BlockSlot>, CommandError> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    if targets.is_empty() {
        for bidx in 0..map.blocks.len() {
            let slot = BlockSlot::World(bidx);
            if seen.insert(slot) {
                out.push(slot);
            }
        }
        if include_entities_when_empty {
            for (eidx, entity) in map.entities.iter().enumerate() {
                for bidx in 0..entity.blocks.len() {
                    let slot = BlockSlot::EntityChild(eidx, bidx);
                    if seen.insert(slot) {
                        out.push(slot);
                    }
                }
            }
        }
        return Ok(out);
    }

    for target in targets {
        let sel = resolve_mutable_targets(map, target)?;
        for bidx in sel.block_indices {
            let slot = BlockSlot::World(bidx);
            if seen.insert(slot) {
                out.push(slot);
            }
        }
        for eidx in sel.entity_indices {
            for bidx in 0..map.entities[eidx].blocks.len() {
                let slot = BlockSlot::EntityChild(eidx, bidx);
                if seen.insert(slot) {
                    out.push(slot);
                }
            }
        }
        for (eidx, bidx) in sel.entity_blocks {
            let slot = BlockSlot::EntityChild(eidx, bidx);
            if seen.insert(slot) {
                out.push(slot);
            }
        }
    }
    Ok(out)
}
