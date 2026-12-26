//! `func_occluder` embedding/fixing and `func_areaportalwindow` conversion optimizers.

use std::collections::BTreeSet;

use glam::DVec3;

use crate::csg::block_has_displacement;
use crate::disp_water::is_water_material;
use crate::map_opt_vis::is_vis_core_block;
use crate::model::{Block, Entity, Map};
use crate::skybox_ring_geom::is_skybox_ring_block;
use crate::vis_helpers::{TOOL_NODRAW, is_tool_material};

pub const TOOL_OCCLUDER: &str = "TOOLS/TOOLSOCCLUDER";
pub const TOOL_AREAPORTAL: &str = "TOOLS/TOOLSAREAPORTAL";
pub const TOOL_BLACK: &str = "TOOLS/TOOLSBLACK";

/// Builds a `func_occluder` inset inside each target wall block (`TOOLSOCCLUDER` on broad faces,
/// `TOOLSNODRAW` on thin side/top/bottom edges).
pub fn embed_occluders_in_targets(map: &Map, target_ids: &[String]) -> Result<Vec<Entity>, String> {
    if target_ids.is_empty() {
        return Err("select at least one wall or detail block to embed func_occluder".to_owned());
    }
    let set: BTreeSet<&str> = target_ids.iter().map(String::as_str).collect();
    let mut blocks = Vec::new();
    for blk in &map.blocks {
        if set.contains(blk.id.as_str()) {
            blocks.push(blk);
        }
    }
    for ent in &map.entities {
        if set.contains(ent.id.as_str()) {
            blocks.extend(ent.blocks.iter());
        } else {
            for blk in &ent.blocks {
                if set.contains(blk.id.as_str()) {
                    blocks.push(blk);
                }
            }
        }
    }
    let existing = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("func_occluder"))
        .count();
    let mut out = Vec::new();
    for blk in blocks {
        if let Some(ent) = build_embedded_occluder_for_block(blk, existing + out.len()) {
            out.push(ent);
        }
    }
    if out.is_empty() {
        return Err("selected blocks are too thin or degenerate for func_occluder".to_owned());
    }
    Ok(out)
}

/// Automatically selects up to `max_auto` (capped `1..=12`) largest interior opaque walls for `func_occluder`.
pub fn plan_auto_wall_occluders(map: &Map, max_auto: usize) -> Vec<Entity> {
    let cap = max_auto.clamp(1, 12);
    let existing_aabbs: Vec<_> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("func_occluder"))
        .flat_map(|e| e.blocks.iter().filter_map(|b| b.bounds().ok()))
        .collect();
    let world_bounds = map
        .blocks
        .iter()
        .filter_map(|b| b.bounds().ok())
        .reduce(|a, b| crate::Aabb {
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        });
    let mut candidates: Vec<(f64, &Block)> = Vec::new();
    let all_blocks = map.blocks.iter().chain(
        map.entities
            .iter()
            .filter(|e| e.classname.eq_ignore_ascii_case("func_detail"))
            .flat_map(|e| e.blocks.iter()),
    );
    for blk in all_blocks {
        if block_has_displacement(blk)
            || is_skybox_ring_block(blk)
            || is_vis_core_block(blk)
            || blk
                .faces
                .iter()
                .all(|f| is_tool_material(&f.material) || is_water_material(&f.material))
        {
            continue;
        }
        let Ok(bb) = blk.bounds() else { continue };
        let sz = bb.size();
        let (major_xy, minor_xy) = (sz.x.max(sz.y), sz.x.min(sz.y));
        if major_xy < 384.0 || sz.z < 160.0 || minor_xy < 16.0 || minor_xy > major_xy * 0.5 {
            continue;
        }
        if let Some(wb) = world_bounds {
            let on_edge = (bb.min.x - wb.min.x).abs() <= 8.0
                || (bb.max.x - wb.max.x).abs() <= 8.0
                || (bb.min.y - wb.min.y).abs() <= 8.0
                || (bb.max.y - wb.max.y).abs() <= 8.0;
            if on_edge {
                continue;
            }
        }
        let overlaps_existing = existing_aabbs.iter().any(|eb| {
            bb.min.x <= eb.max.x + 16.0
                && bb.max.x >= eb.min.x - 16.0
                && bb.min.y <= eb.max.y + 16.0
                && bb.max.y >= eb.min.y - 16.0
                && bb.min.z <= eb.max.z + 16.0
                && bb.max.z >= eb.min.z - 16.0
        });
        if !overlaps_existing {
            candidates.push((major_xy * sz.z, blk));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    let base_idx = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("func_occluder"))
        .count();
    let mut out = Vec::new();
    for (_, blk) in candidates.into_iter().take(cap) {
        if let Some(ent) = build_embedded_occluder_for_block(blk, base_idx + out.len()) {
            out.push(ent);
        }
    }
    out
}

/// Repairs `func_occluder` entities that textured all 6 faces with `toolsoccluder`.
pub fn fix_occluder_edge_faces(map: &Map) -> Vec<(String, Entity)> {
    let mut fixes = Vec::new();
    for ent in &map.entities {
        if !ent.classname.eq_ignore_ascii_case("func_occluder") {
            continue;
        }
        let mut next = ent.clone();
        let mut changed = false;
        for blk in &mut next.blocks {
            let occ_count = blk
                .faces
                .iter()
                .filter(|f| f.material.to_ascii_lowercase().contains("toolsoccluder"))
                .count();
            if occ_count < 5 {
                continue;
            }
            let Ok(rec) = blk.reconstruct() else { continue };
            // Retain the two largest-area opposing occluder faces (works at any rotation or tilt).
            let mut face_areas: Vec<(usize, f64, DVec3)> = rec
                .faces
                .iter()
                .filter(|rf| {
                    blk.faces
                        .get(rf.face_index)
                        .is_some_and(|f| f.material.to_ascii_lowercase().contains("toolsoccluder"))
                })
                .map(|rf| (rf.face_index, poly_area(&rf.vertices), rf.normal_out))
                .collect();
            face_areas.sort_by(|a, b| b.1.total_cmp(&a.1));
            let Some(&(keep_a, _, norm_a)) = face_areas.first() else {
                continue;
            };
            let keep_b = face_areas
                .iter()
                .skip(1)
                .find(|&&(_, _, n)| n.dot(norm_a) < -0.5)
                .map(|&(fi, _, _)| fi);
            for (fi, face) in blk.faces.iter_mut().enumerate() {
                let keep_occ = fi == keep_a || keep_b == Some(fi);
                if !keep_occ && face.material.to_ascii_lowercase().contains("toolsoccluder") {
                    face.material = TOOL_NODRAW.to_owned();
                    changed = true;
                }
            }
        }
        if changed {
            fixes.push((ent.id.clone(), next));
        }
    }
    fixes
}

/// Converts selected opening block(s) into a `func_areaportalwindow` + linked `func_brush` fade quad.
pub fn convert_blocks_to_areaportal_window(
    map: &Map,
    target_ids: &[String],
    fade_start_hu: u32,
    fade_end_hu: u32,
) -> Result<(Vec<String>, Vec<Entity>), String> {
    if target_ids.is_empty() {
        return Err(
            "select at least one opening block to convert to func_areaportalwindow".to_owned(),
        );
    }
    let set: BTreeSet<&str> = target_ids.iter().map(String::as_str).collect();
    let f_start = fade_start_hu.clamp(256, 8_192);
    let f_end = fade_end_hu.max(f_start + 128).min(12_288);
    let mut used_names: BTreeSet<String> = BTreeSet::new();
    for ent in &map.entities {
        used_names.insert(ent.id.clone());
        if let Some(n) = &ent.name {
            used_names.insert(n.clone());
        }
        if let Some((_, tn)) = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("targetname"))
        {
            used_names.insert(tn.clone());
        }
    }
    let mut idx = 0usize;
    let mut removed_ids = Vec::new();
    let mut created = Vec::new();
    for blk in &map.blocks {
        if !set.contains(blk.id.as_str()) || block_has_displacement(blk) {
            continue;
        }
        let Ok(bb) = blk.bounds() else { continue };
        while used_names.contains(&format!("apw_fade_bg_{idx}"))
            || used_names.contains(&format!("apw_window_{idx}"))
        {
            idx += 1;
        }
        let bg_name = format!("apw_fade_bg_{idx}");
        let apw_name = format!("apw_window_{idx}");
        used_names.insert(bg_name.clone());
        used_names.insert(apw_name.clone());
        idx += 1;

        let mut portal_blk = blk.clone();
        portal_blk.name = Some(apw_name.clone());
        for f in &mut portal_blk.faces {
            f.material = TOOL_AREAPORTAL.to_owned();
        }
        let apw = Entity::brush(&apw_name, "func_areaportalwindow", vec![portal_blk])
            .with_name(&apw_name)
            .with_property("portalversion", "1")
            .with_property("FadeStartDist", f_start.to_string())
            .with_property("FadeDist", f_end.to_string())
            .with_property("TranslucencyLimit", "0")
            .with_property("target", &bg_name);

        let inset = DVec3::new(
            (bb.size().x * 0.25).min(2.0),
            (bb.size().y * 0.25).min(2.0),
            (bb.size().z * 0.1).min(2.0),
        );
        let bg_blk = Block::from_aabb(&bg_name, bb.min + inset, bb.max - inset, TOOL_BLACK)
            .unwrap_or_else(|_| blk.clone());
        let bg = Entity::brush(&bg_name, "func_brush", vec![bg_blk])
            .with_name(&bg_name)
            .with_property("targetname", &bg_name)
            .with_property("Solidity", "1")
            .with_property("disableshadows", "1")
            .with_property("disablereceiveshadows", "1");

        removed_ids.push(blk.id.clone());
        created.push(apw);
        created.push(bg);
    }
    if created.is_empty() {
        return Err("no matching worldspawn opening blocks found".to_owned());
    }
    Ok((removed_ids, created))
}

fn build_embedded_occluder_for_block(blk: &Block, index: usize) -> Option<Entity> {
    let bb = blk.bounds().ok()?;
    let sz = bb.size();
    let thin_x = sz.x <= sz.y;
    let (thick, span) = if thin_x { (sz.x, sz.y) } else { (sz.y, sz.x) };
    if thick < 12.0 || span < 64.0 || sz.z < 64.0 {
        return None;
    }
    let inset_t = ((thick - 8.0) * 0.5).clamp(0.0, 4.0);
    let inset_s = (span * 0.05).min(4.0);
    let inset_z = (sz.z * 0.05).min(4.0);
    let (bmin, bmax) = if thin_x {
        (
            DVec3::new(bb.min.x + inset_t, bb.min.y + inset_s, bb.min.z + inset_z),
            DVec3::new(bb.max.x - inset_t, bb.max.y - inset_s, bb.max.z - inset_z),
        )
    } else {
        (
            DVec3::new(bb.min.x + inset_s, bb.min.y + inset_t, bb.min.z + inset_z),
            DVec3::new(bb.max.x - inset_s, bb.max.y - inset_t, bb.max.z - inset_z),
        )
    };
    let name = format!("opt_occluder_{index}");
    let mut occ = Block::from_aabb(&name, bmin, bmax, TOOL_NODRAW).ok()?;
    occ.name = Some(name.clone());
    for face in &mut occ.faces {
        let n = face.plane.normal;
        let is_broad = if thin_x {
            n.x.abs() > 0.85
        } else {
            n.y.abs() > 0.85
        };
        if is_broad {
            face.material = TOOL_OCCLUDER.to_owned();
        }
    }
    Some(
        Entity::brush(&name, "func_occluder", vec![occ])
            .with_name(name)
            .with_property("StartActive", "1"),
    )
}

fn poly_area(verts: &[DVec3]) -> f64 {
    if verts.len() < 3 {
        return 0.0;
    }
    let v0 = verts[0];
    let mut sum = DVec3::ZERO;
    for pair in verts[1..].windows(2) {
        sum += (pair[0] - v0).cross(pair[1] - v0);
    }
    0.5 * sum.length()
}
