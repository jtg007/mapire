//! Revision-cached displacement picker and zero-mutation live sculpting/painting preview engine.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_session::{
    Block, DisplacementGrid, Face, Map, SculptBrushKind, SculptStrokeSpec, Session,
    apply_sculpt_sample_ext, stitch_displacement_alphas, stitch_displacement_seams,
};
use omni_view::{Camera, ScenePicker, SculptBrushPreview};

use crate::gui::studio_51a_state::{
    TerrainSculptState, effective_target_alpha, sculpt_brush_color,
};

const SEAM_NEIGHBOR_PAD_HU: f64 = 4.0;
const MIN_SAMPLE_MOVE_HU: f64 = 1e-3;

#[derive(Debug, Clone)]
struct DispBBox {
    block_idx: usize,
    bmin: DVec3,
    bmax: DVec3,
}

#[derive(Debug)]
struct TerrainDragState {
    stroke: SculptStrokeSpec,
    last_hit: DVec3,
    last_normal: DVec3,
    auto_stitch: bool,
    reground_entities: bool,
    disp_bboxes: Vec<DispBBox>,
    loaded_ids: BTreeSet<String>,
    local_blocks: Vec<Block>,
    orig_arcs: BTreeMap<(String, usize), Arc<DisplacementGrid>>,
    overrides: BTreeMap<(String, usize), Arc<DisplacementGrid>>,
}

/// Owns the revision-cached displacement `ScenePicker` and transient live-drag sculpt preview.
#[derive(Default)]
pub(crate) struct TerrainToolSession {
    picker_key: Option<(u64, u64)>,
    picker: Option<ScenePicker>,
    drag: Option<TerrainDragState>,
}

impl TerrainToolSession {
    pub(crate) const fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    pub(crate) fn overrides(&self) -> &BTreeMap<(String, usize), Arc<DisplacementGrid>> {
        static EMPTY: BTreeMap<(String, usize), Arc<DisplacementGrid>> = BTreeMap::new();
        self.drag.as_ref().map_or(&EMPTY, |d| &d.overrides)
    }

    /// Raycasts visible displacement tiles using a BVH cached by `(session.revision(), hidden_hash)`.
    /// Falls back to the horizontal `z = fallback_z` plane when `fallback_z` is provided and no
    /// displacement triangle was hit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn raycast_surface(
        &mut self,
        sess: &Session,
        hidden: &BTreeSet<String>,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        z_cutaway_max: Option<f64>,
        fallback_z: Option<f64>,
    ) -> Option<(DVec3, DVec3)> {
        let ray = camera.screen_ray(norm[0], norm[1], aspect);
        self.ensure_picker(sess, hidden);
        if let Some(picker) = &self.picker
            && let Some(hit) = picker.pick_solid_surface_with_cutaway(ray, z_cutaway_max)
        {
            return Some(hit);
        }
        let z = fallback_z?;
        let pt = Camera::project_ray_to_plane(ray, DVec3::new(0.0, 0.0, z), DVec3::Z)?;
        Some((pt, DVec3::Z))
    }

    /// Begins a transient live sculpt/paint stroke against `sess.map()` without mutating `Session`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_drag(
        &mut self,
        sess: &Session,
        hidden: &BTreeSet<String>,
        ui_sculpt: &mut TerrainSculptState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        z_cutaway_max: Option<f64>,
        shift: bool,
        alt: bool,
    ) -> bool {
        if !map_has_displacement(sess.map()) {
            return false;
        }
        let Some((hit, normal)) =
            self.raycast_surface(sess, hidden, camera, norm, aspect, z_cutaway_max, None)
        else {
            return false;
        };
        let brush = ui_sculpt.effective_brush(shift, alt);
        let radius_hu = ui_sculpt.radius_hu.clamp(16.0, 4096.0);
        let strength_hu = ui_sculpt.strength_hu.clamp(0.5, 256.0);
        let falloff = ui_sculpt.falloff.clamp(0.0, 1.0);
        let brush_normal = (brush == SculptBrushKind::CaveCarve).then(|| {
            let dir = if alt { -normal } else { normal };
            dir.to_array()
        });
        let target_alpha = effective_target_alpha(ui_sculpt.brush, shift, alt);
        let biome_slope_deg = (brush == SculptBrushKind::MultiBiome)
            .then(|| ui_sculpt.biome_slope_deg.clamp(10.0, 70.0));
        let reground_entities =
            if is_alpha_paint_brush(brush) || brush == SculptBrushKind::CaveCarve {
                false
            } else {
                ui_sculpt.reground_entities
            };
        let stroke = SculptStrokeSpec {
            brush,
            samples: Vec::new(),
            radius_hu,
            strength_hu,
            falloff,
            target_z: Some(hit.z),
            target_ids: Vec::new(),
            brush_normal,
            target_alpha,
            biome_slope_deg,
        };
        let disp_bboxes = collect_disp_bboxes(sess.map(), hidden);
        let mut drag = TerrainDragState {
            stroke,
            last_hit: hit,
            last_normal: normal,
            auto_stitch: ui_sculpt.auto_stitch,
            reground_entities,
            disp_bboxes,
            loaded_ids: BTreeSet::new(),
            local_blocks: Vec::new(),
            orig_arcs: BTreeMap::new(),
            overrides: BTreeMap::new(),
        };
        apply_drag_sample(&mut drag, sess.map(), hit);
        ui_sculpt.hover_hit = Some((hit.to_array(), normal.to_array()));
        ui_sculpt.live_drag_brush = Some(brush);
        ui_sculpt.live_drag_hit_z = Some(hit.z);
        ui_sculpt.live_drag_alpha = compute_live_drag_alpha(&drag);
        ui_sculpt.ramp_start = (brush == SculptBrushKind::Ramp).then_some(hit.to_array());
        self.drag = Some(drag);
        true
    }

    /// Advances the active transient sculpt stroke, updating `overrides` and cursor visuals.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn move_drag(
        &mut self,
        sess: &Session,
        hidden: &BTreeSet<String>,
        ui_sculpt: &mut TerrainSculptState,
        camera: &Camera,
        norm: [f64; 2],
        aspect: f64,
        z_cutaway_max: Option<f64>,
    ) -> bool {
        let Some(fallback_z) = self.drag.as_ref().map(|d| d.last_hit.z) else {
            return false;
        };
        let hit_opt = self.raycast_surface(
            sess,
            hidden,
            camera,
            norm,
            aspect,
            z_cutaway_max,
            Some(fallback_z),
        );
        let Some(drag) = self.drag.as_mut() else {
            return false;
        };
        let Some((hit, normal)) = hit_opt else {
            return true;
        };
        drag.last_hit = hit;
        drag.last_normal = normal;
        ui_sculpt.hover_hit = Some((hit.to_array(), normal.to_array()));
        ui_sculpt.live_drag_hit_z = Some(hit.z);
        if drag
            .stroke
            .samples
            .last()
            .is_some_and(|p| DVec3::from_array(*p).distance(hit) < MIN_SAMPLE_MOVE_HU)
        {
            return true;
        }
        apply_drag_sample(drag, sess.map(), hit);
        ui_sculpt.live_drag_alpha = compute_live_drag_alpha(drag);
        true
    }

    /// Takes the finished stroke spec, flags, and sorted unique touched block IDs so the caller
    /// commits 1 atomic undoable transaction (including targeted cave backside sealing).
    pub(crate) fn finish_drag(
        &mut self,
        ui_sculpt: &mut TerrainSculptState,
    ) -> Option<(SculptStrokeSpec, bool, bool, Vec<String>)> {
        let drag = self.drag.take()?;
        let mut touched: Vec<String> = drag.overrides.keys().map(|(id, _)| id.clone()).collect();
        touched.sort();
        touched.dedup();
        ui_sculpt.clear_drag_visuals();
        Some((
            drag.stroke,
            drag.auto_stitch,
            drag.reground_entities,
            touched,
        ))
    }

    /// Drops the active transient sculpt preview without touching `Session`.
    pub(crate) fn cancel_drag(&mut self, ui_sculpt: &mut TerrainSculptState) -> bool {
        let had = self.drag.take().is_some();
        ui_sculpt.clear_drag_visuals();
        had
    }

    /// Builds the live 3D concentric ring preview for `OverlayState::sculpt_brush_preview`.
    pub(crate) fn brush_preview(
        &self,
        ui_sculpt: &TerrainSculptState,
    ) -> Option<SculptBrushPreview> {
        let (center, normal) = ui_sculpt.hover_hit?;
        let active_brush = ui_sculpt.live_drag_brush.unwrap_or(ui_sculpt.brush);
        let radius_hu = ui_sculpt.radius_hu.clamp(16.0, 4096.0);
        let inner_radius_hu = radius_hu * (1.0 - ui_sculpt.falloff).clamp(0.05, 0.95);
        let ramp_start = (active_brush == SculptBrushKind::Ramp)
            .then_some(ui_sculpt.ramp_start)
            .flatten();
        Some(SculptBrushPreview {
            center,
            normal,
            radius_hu,
            inner_radius_hu,
            ramp_start,
            color: sculpt_brush_color(active_brush),
        })
    }

    fn ensure_picker(&mut self, sess: &Session, hidden: &BTreeSet<String>) {
        let key = (sess.revision(), fnv1a_hidden_hash(hidden));
        if self.picker_key == Some(key) {
            return;
        }
        let mut skip = hidden.clone();
        // Without any terrain the visible blocks are the ground.
        let terrain = map_has_displacement(sess.map());
        let is_ground = |f: &Face| {
            let tool = f.material.to_ascii_lowercase().starts_with("tools/");
            f.displacement.is_some() || !terrain && !tool
        };
        for block in &sess.map().blocks {
            if !block.faces.iter().any(is_ground) {
                skip.insert(block.id.clone());
            }
        }
        for ent in &sess.map().entities {
            skip.insert(ent.id.clone());
        }
        self.picker = Some(ScenePicker::build(sess.map(), &skip));
        self.picker_key = Some(key);
    }
}

pub(crate) const fn is_alpha_paint_brush(brush: SculptBrushKind) -> bool {
    matches!(
        brush,
        SculptBrushKind::PaintAlpha | SculptBrushKind::MultiBiome
    )
}

pub(crate) fn map_has_displacement(map: &Map) -> bool {
    map.blocks
        .iter()
        .any(|b| b.faces.iter().any(|f| f.displacement.is_some()))
}

fn fnv1a_hidden_hash(hidden: &BTreeSet<String>) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for id in hidden {
        for byte in id.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn collect_disp_bboxes(map: &Map, hidden: &BTreeSet<String>) -> Vec<DispBBox> {
    let mut out = Vec::new();
    for (block_idx, block) in map.blocks.iter().enumerate() {
        if hidden.contains(&block.id) || !block.faces.iter().any(|f| f.displacement.is_some()) {
            continue;
        }
        if let Ok(bb) = block.bounds() {
            out.push(DispBBox {
                block_idx,
                bmin: bb.min,
                bmax: bb.max,
            });
        }
    }
    out
}

fn apply_drag_sample(drag: &mut TerrainDragState, map: &Map, center: DVec3) {
    let prev = drag.stroke.samples.last().copied().map(DVec3::from_array);
    let start = drag
        .stroke
        .samples
        .first()
        .copied()
        .map_or(center, DVec3::from_array);

    let (mut qmin, mut qmax) = (center, center);
    if let Some(p) = prev {
        qmin = qmin.min(p);
        qmax = qmax.max(p);
    }
    if drag.stroke.brush == SculptBrushKind::Ramp {
        qmin = qmin.min(start);
        qmax = qmax.max(start);
    }
    let pad = DVec3::splat(drag.stroke.radius_hu + SEAM_NEIGHBOR_PAD_HU);
    ensure_local_blocks(drag, map, qmin - pad, qmax + pad);

    let affected = apply_sculpt_sample_ext(
        &mut drag.local_blocks,
        drag.stroke.brush,
        center,
        prev,
        start,
        drag.stroke.radius_hu,
        drag.stroke.strength_hu,
        drag.stroke.falloff,
        drag.stroke.target_z,
        &drag.stroke.target_ids,
        drag.stroke.brush_normal.map(DVec3::from_array),
        drag.stroke.target_alpha,
        drag.stroke.biome_slope_deg,
    );
    drag.stroke.samples.push(center.to_array());

    if !affected.is_empty() && drag.auto_stitch {
        let mut touched_ids: Vec<String> = affected.into_iter().map(|(id, _)| id).collect();
        touched_ids.sort();
        touched_ids.dedup();
        if is_alpha_paint_brush(drag.stroke.brush) {
            let _ = stitch_displacement_alphas(&mut drag.local_blocks, &touched_ids);
        } else {
            let _ = stitch_displacement_seams(&mut drag.local_blocks, &touched_ids);
        }
    }
    refresh_overrides(drag);
}

fn ensure_local_blocks(drag: &mut TerrainDragState, map: &Map, qmin: DVec3, qmax: DVec3) {
    let mut to_load = Vec::new();
    let mut newly_added = Vec::new();
    for entry in &drag.disp_bboxes {
        let block = &map.blocks[entry.block_idx];
        if drag.loaded_ids.contains(&block.id) {
            continue;
        }
        if aabb_overlaps(entry.bmin, entry.bmax, qmin, qmax) {
            to_load.push(entry.block_idx);
            newly_added.push((entry.bmin, entry.bmax));
        }
    }
    // Load immediate seam neighbors so local stitching matches committed cross-tile seams.
    if !newly_added.is_empty() {
        let pad = DVec3::splat(SEAM_NEIGHBOR_PAD_HU);
        for entry in &drag.disp_bboxes {
            let block = &map.blocks[entry.block_idx];
            if drag.loaded_ids.contains(&block.id) || to_load.contains(&entry.block_idx) {
                continue;
            }
            if newly_added
                .iter()
                .any(|&(a, b)| aabb_overlaps(entry.bmin, entry.bmax, a - pad, b + pad))
            {
                to_load.push(entry.block_idx);
            }
        }
    }
    for block_idx in to_load {
        push_local_block(drag, &map.blocks[block_idx]);
    }
}

fn aabb_overlaps(amin: DVec3, amax: DVec3, bmin: DVec3, bmax: DVec3) -> bool {
    amax.x >= bmin.x
        && amin.x <= bmax.x
        && amax.y >= bmin.y
        && amin.y <= bmax.y
        && amax.z >= bmin.z
        && amin.z <= bmax.z
}

fn push_local_block(drag: &mut TerrainDragState, block: &Block) {
    drag.loaded_ids.insert(block.id.clone());
    for (fi, face) in block.faces.iter().enumerate() {
        if let Some(grid) = &face.displacement {
            drag.orig_arcs
                .insert((block.id.clone(), fi), Arc::clone(grid));
        }
    }
    drag.local_blocks.push(block.clone());
}

fn refresh_overrides(drag: &mut TerrainDragState) {
    for block in &drag.local_blocks {
        for (fi, face) in block.faces.iter().enumerate() {
            if let Some(grid) = &face.displacement {
                let key = (block.id.clone(), fi);
                if drag
                    .orig_arcs
                    .get(&key)
                    .is_some_and(|orig| !Arc::ptr_eq(orig, grid))
                {
                    drag.overrides.insert(key, Arc::clone(grid));
                }
            }
        }
    }
}

fn compute_live_drag_alpha(drag: &TerrainDragState) -> Option<f32> {
    if !is_alpha_paint_brush(drag.stroke.brush) {
        return None;
    }
    let (mut sum, mut count) = (0.0_f64, 0usize);
    for (key, next_grid) in &drag.overrides {
        let Some(orig_grid) = drag.orig_arcs.get(key) else {
            continue;
        };
        for (&a, &b) in orig_grid.alphas.iter().zip(next_grid.alphas.iter()) {
            if (b - a).abs() > 1e-4 {
                sum += f64::from(b);
                count += 1;
            }
        }
    }
    if count > 0 {
        return Some((sum / count as f64) as f32);
    }
    let first = drag.overrides.values().next()?;
    if first.alphas.is_empty() {
        return None;
    }
    let mean = first.alphas.iter().copied().map(f64::from).sum::<f64>() / first.alphas.len() as f64;
    Some(mean as f32)
}
