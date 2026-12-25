use std::collections::BTreeSet;
use std::f64::consts::TAU;

use glam::{DVec2, DVec3};
use omni_map::{Block, Entity, Map, is_water_material};

use crate::displacement::block_has_displacement;
use crate::overlay_compile::append_colored_edges;
use crate::overlays::{CollisionGhostHull, EmpTacticalOverlay, HeatmapCellOverlay, push_line};
use crate::textures::canonical_material_key;
use crate::vertex::LineVertex;

/// Emerald green color for clean/passable collision ghost wireframe edges.
pub(crate) const COLLISION_GHOST_OK_COLOR: [f32; 4] = [0.16, 0.90, 0.46, 0.88];

/// Crimson red color for colliding/stuck collision ghost wireframe edges.
pub(crate) const COLLISION_GHOST_BLOCKED_COLOR: [f32; 4] = [0.98, 0.24, 0.24, 0.96];

/// Emerald color for buildable/passable heatmap cells (`class == 0`).
pub(crate) const HEATMAP_OK_COLOR: [f32; 4] = [0.16, 0.88, 0.46, 0.82];

/// Amber color for caution/marginal heatmap cells (`class == 1`).
pub(crate) const HEATMAP_CAUTION_COLOR: [f32; 4] = [0.98, 0.74, 0.18, 0.88];

/// Crimson color for blocked/steep heatmap cells (`class >= 2`).
pub(crate) const HEATMAP_BLOCKED_COLOR: [f32; 4] = [0.96, 0.26, 0.26, 0.90];

const HEATMAP_CELL_LIFT_Z: f64 = 3.5;
const EMP_TACTICAL_LIFT_Z: f64 = 6.0;
const TACTICAL_RING_SEGMENTS: usize = 32;
const VF_EXIT_LANE_HALF_WIDTH_HU: f64 = 192.0;

/// Emits crisp horizontal bordered heatmap squares lifted `+3.5 HU` above the surface.
///
/// Uses redundant shape coding for color-blind clarity: `class == 0` emerald hollow square,
/// `class == 1` amber square with diagonal slash, and `class >= 2` crimson square with X-cross.
pub(crate) fn append_heatmap_cells(cells: &[HeatmapCellOverlay], lines: &mut Vec<LineVertex>) {
    lines.reserve(cells.len().saturating_mul(12));
    for cell in cells {
        let p = DVec3::from_array(cell.pos);
        if !p.is_finite() || !cell.half_extent_hu.is_finite() || cell.half_extent_hu <= 0.0 {
            continue;
        }
        let color = match cell.class {
            0 => HEATMAP_OK_COLOR,
            1 => HEATMAP_CAUTION_COLOR,
            _ => HEATMAP_BLOCKED_COLOR,
        };
        let h = f64::from(cell.half_extent_hu);
        let z = (p.z + HEATMAP_CELL_LIFT_Z) as f32;
        let c0 = [(p.x - h) as f32, (p.y - h) as f32, z];
        let c1 = [(p.x + h) as f32, (p.y - h) as f32, z];
        let c2 = [(p.x + h) as f32, (p.y + h) as f32, z];
        let c3 = [(p.x - h) as f32, (p.y + h) as f32, z];
        push_line(lines, c0, c1, color);
        push_line(lines, c1, c2, color);
        push_line(lines, c2, c3, color);
        push_line(lines, c3, c0, color);
        if cell.class == 1 {
            push_line(lines, c0, c2, color);
        } else if cell.class >= 2 {
            push_line(lines, c0, c2, color);
            push_line(lines, c1, c3, color);
        }
    }
}

/// Emits color-coded 32-segment horizontal `emp_*` tactical rings (`+6.0 HU` lifted) using
/// `glam::DVec2::from_angle`, plus a `384 HU`-wide Vehicle Factory exit-lane box and forward
/// chevron arrow when `forward_xy` is provided and `exit_lane_length_hu > 0.0`.
pub(crate) fn append_emp_tactical_overlays(
    items: &[EmpTacticalOverlay],
    lines: &mut Vec<LineVertex>,
) {
    lines.reserve(items.len().saturating_mul(TACTICAL_RING_SEGMENTS * 2));
    for item in items {
        let center = DVec3::from_array(item.center);
        if !center.is_finite() {
            continue;
        }
        let z = center.z + EMP_TACTICAL_LIFT_Z;
        if item.radius_hu.is_finite() && item.radius_hu > 0.0 {
            emit_horizontal_ring(center.x, center.y, z, item.radius_hu, item.color, lines);
        }
        if let Some([fx, fy]) = item.forward_xy
            && item.exit_lane_length_hu.is_finite()
            && item.exit_lane_length_hu > 0.0
        {
            emit_vf_exit_lane(
                DVec2::new(center.x, center.y),
                z,
                DVec2::new(fx, fy),
                item.exit_lane_length_hu,
                item.color,
                lines,
            );
        }
    }
}

fn emit_horizontal_ring(
    cx: f64,
    cy: f64,
    z: f64,
    radius: f64,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    let step = TAU / (TACTICAL_RING_SEGMENTS as f64);
    let mut prev = {
        let d = DVec2::from_angle(0.0);
        DVec3::new(cx + d.x * radius, cy + d.y * radius, z)
            .as_vec3()
            .to_array()
    };
    for i in 1..=TACTICAL_RING_SEGMENTS {
        let angle = if i == TACTICAL_RING_SEGMENTS {
            0.0
        } else {
            (i as f64) * step
        };
        let d = DVec2::from_angle(angle);
        let curr = DVec3::new(cx + d.x * radius, cy + d.y * radius, z)
            .as_vec3()
            .to_array();
        push_line(lines, prev, curr, color);
        prev = curr;
    }
}

fn emit_vf_exit_lane(
    base_xy: DVec2,
    z: f64,
    fwd_raw: DVec2,
    length_hu: f64,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    if !fwd_raw.is_finite() || fwd_raw.length_squared() <= 1e-12 {
        return;
    }
    let fwd = fwd_raw.normalize_or_zero();
    let right = DVec2::new(fwd.y, -fwd.x);
    let half_w = VF_EXIT_LANE_HALF_WIDTH_HU;
    let tip_xy = base_xy + fwd * length_hu;
    let to_pt = |xy: DVec2| DVec3::new(xy.x, xy.y, z).as_vec3().to_array();

    let b0 = to_pt(base_xy - right * half_w);
    let b1 = to_pt(base_xy + right * half_w);
    let t1 = to_pt(tip_xy + right * half_w);
    let t0 = to_pt(tip_xy - right * half_w);
    let base = to_pt(base_xy);
    let tip = to_pt(tip_xy);

    let wing_back = (length_hu * 0.25).clamp(24.0, 128.0).min(length_hu);
    let wing_half = half_w * 0.5;
    let w_left = to_pt(tip_xy - fwd * wing_back - right * wing_half);
    let w_right = to_pt(tip_xy - fwd * wing_back + right * wing_half);

    lines.reserve(14);
    push_line(lines, b0, b1, color);
    push_line(lines, b1, t1, color);
    push_line(lines, t1, t0, color);
    push_line(lines, t0, b0, color);
    push_line(lines, base, tip, color);
    push_line(lines, w_left, tip, color);
    push_line(lines, w_right, tip, color);
}

/// Emits finite collision ghost wireframe hull edges in emerald (clean) or crimson (blocked).
pub(crate) fn append_collision_ghost_hulls(
    hulls: &[CollisionGhostHull],
    lines: &mut Vec<LineVertex>,
) {
    for hull in hulls {
        let color = if hull.blocked {
            COLLISION_GHOST_BLOCKED_COLOR
        } else {
            COLLISION_GHOST_OK_COLOR
        };
        append_colored_edges(&hull.edges, color, lines);
    }
}

/// Emits unfiltered emerald/crimson wireframe edges for all solid worldspawn brushes (using
/// displaced surface quad edges for displacement blocks) and solid brush entities matching
/// `omni_map::collision_bvh`, ignoring `selection.hidden_ids` and GPU Z-Cutaway.
pub(crate) fn append_collision_ghost_brushes(
    map: &Map,
    blocked_ids: &BTreeSet<String>,
    lines: &mut Vec<LineVertex>,
) {
    for block in &map.blocks {
        let color = if blocked_ids.contains(&block.id) {
            COLLISION_GHOST_BLOCKED_COLOR
        } else {
            COLLISION_GHOST_OK_COLOR
        };
        append_collision_ghost_block(block, color, lines);
    }
    for entity in &map.entities {
        if entity.is_brush_entity() && is_collision_ghost_brush_entity(entity) {
            let ent_blocked = blocked_ids.contains(&entity.id);
            for block in &entity.blocks {
                let color = if ent_blocked || blocked_ids.contains(&block.id) {
                    COLLISION_GHOST_BLOCKED_COLOR
                } else {
                    COLLISION_GHOST_OK_COLOR
                };
                append_collision_ghost_block(block, color, lines);
            }
        }
    }
}

fn is_collision_ghost_brush_entity(entity: &Entity) -> bool {
    let low = entity.classname.trim().to_ascii_lowercase();
    if !matches!(
        low.as_str(),
        "func_detail"
            | "func_brush"
            | "func_wall"
            | "func_door"
            | "func_movelinear"
            | "func_tracktrain"
    ) {
        return false;
    }
    !(low == "func_brush"
        && entity
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("Solidity"))
            .is_some_and(|(_, v)| v.trim() == "1"))
}

fn is_ghost_non_solid_tool(mat_key: &str) -> bool {
    mat_key.contains("toolstrigger")
        || mat_key.contains("toolshint")
        || mat_key.contains("toolsskip")
        || mat_key.contains("toolsareaportal")
        || mat_key.contains("toolsoccluder")
        || mat_key.contains("toolsinvisible")
        || mat_key.contains("toolsfog")
        || mat_key.contains("toolsblocklight")
        || mat_key.contains("toolsblocklos")
}

fn is_solid_collision_ghost_block(block: &Block) -> bool {
    if block.faces.is_empty() {
        return false;
    }
    let mut all_non_solid_tools = true;
    for face in &block.faces {
        let mat_key = canonical_material_key(&face.material);
        if is_water_material(&mat_key)
            || mat_key.contains("toolstrigger")
            || mat_key.contains("toolshint")
            || mat_key.contains("toolsareaportal")
            || mat_key.contains("toolsoccluder")
        {
            return false;
        }
        if !is_ghost_non_solid_tool(&mat_key) {
            all_non_solid_tools = false;
        }
    }
    !all_non_solid_tools
}

fn append_collision_ghost_block(block: &Block, color: [f32; 4], lines: &mut Vec<LineVertex>) {
    if block_has_displacement(block) {
        append_collision_ghost_displacements(block, color, lines);
        return;
    }
    if !is_solid_collision_ghost_block(block) {
        return;
    }
    let Ok(reconstructed) = block.reconstruct() else {
        return;
    };
    let mut seen_edges: BTreeSet<([i64; 3], [i64; 3])> = BTreeSet::new();
    for rface in &reconstructed.faces {
        let n = rface.vertices.len();
        if n < 3 {
            continue;
        }
        for i in 0..n {
            let a = rface.vertices[i];
            let b = rface.vertices[(i + 1) % n];
            if !a.is_finite() || !b.is_finite() {
                continue;
            }
            let ka = quantize_edge_key(a);
            let kb = quantize_edge_key(b);
            if ka == kb {
                continue;
            }
            let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
            if seen_edges.insert(key) {
                push_line(lines, a.as_vec3().to_array(), b.as_vec3().to_array(), color);
            }
        }
    }
}

fn append_collision_ghost_displacements(
    block: &Block,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    let Ok(reconstructed) = block.reconstruct() else {
        return;
    };
    let mut emit = |a: DVec3, b: DVec3| {
        if a.is_finite() && b.is_finite() {
            push_line(lines, a.as_vec3().to_array(), b.as_vec3().to_array(), color);
        }
    };
    for rface in &reconstructed.faces {
        let Some(disp) = block
            .faces
            .get(rface.face_index)
            .and_then(|f| f.displacement.as_deref())
        else {
            continue;
        };
        let Some((pos, _)) = disp.eval_world_positions(&rface.vertices, rface.normal_out) else {
            continue;
        };
        let side = disp.side();
        if side < 2 || pos.len() != side * side {
            continue;
        }
        for r in 0..side {
            for c in 0..side {
                let idx = r * side + c;
                if c + 1 < side {
                    emit(pos[idx], pos[idx + 1]);
                }
                if r + 1 < side {
                    emit(pos[idx], pos[idx + side]);
                }
            }
        }
    }
}

#[inline]
fn quantize_edge_key(v: DVec3) -> [i64; 3] {
    [
        (v.x * 64.0).round() as i64,
        (v.y * 64.0).round() as i64,
        (v.z * 64.0).round() as i64,
    ]
}
