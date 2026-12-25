//! Paket 7.2 pure-view Playtest 3D overlays (vehicle hull, wheel suspension rays, Commander
//! placement footprint, open `func_door` bounds, and live Entity I/O pulse beacons).

use glam::DVec3;
use omni_map::Aabb;
use serde::{Deserialize, Serialize};

use crate::model_mesh::source_angle_matrix;
use crate::overlays::{append_wire_aabb, push_line};
use crate::vertex::LineVertex;

const VEHICLE_OK_COLOR: [f32; 4] = [0.18, 0.94, 0.56, 0.96];
const VEHICLE_BLOCKED_COLOR: [f32; 4] = [0.98, 0.24, 0.24, 0.98];
const WHEEL_OK_COLOR: [f32; 4] = [0.20, 0.92, 0.52, 0.94];
const WHEEL_UNLOADED_COLOR: [f32; 4] = [0.98, 0.78, 0.20, 0.94];
const WHEEL_SCRAPE_COLOR: [f32; 4] = [0.98, 0.26, 0.24, 0.96];
const COMMANDER_VALID_COLOR: [f32; 4] = [0.18, 0.94, 0.48, 0.96];
const COMMANDER_INVALID_COLOR: [f32; 4] = [0.98, 0.24, 0.24, 0.96];
const OPEN_DOOR_COLOR: [f32; 4] = [0.98, 0.74, 0.22, 0.72];
const IO_PULSE_COLOR: [f32; 4] = [0.24, 0.94, 1.0, 0.96];

const IO_PULSE_RADIUS_HU: f64 = 18.0;
const WHEEL_TICK_HU: f64 = 6.0;
const COMMANDER_LIFT_Z: f64 = 3.0;

const OBB_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];

/// Commander building placement footprint rendered during live Playtest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommanderCursorOverlay {
    pub pos: [f64; 3],
    pub half_extents: [f64; 3],
    pub yaw_deg: f64,
    pub ring_points: [[f64; 3]; 8],
    pub valid: bool,
}

/// Dynamic StudioMDL mesh placement rendered during live Playtest (e.g. Empires vehicle hull,
/// rotating turret, and cannon casting real-time sun shadows).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestModelPlacement {
    pub model_key: String,
    pub origin: [f64; 3],
    pub angles_deg: [f64; 3],
}

/// Pure-view snapshot for active Playtest 3D overlays (`OverlayState::playtest_overlay`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaytestOverlay {
    pub active: bool,
    pub vehicle_hull_center: [f64; 3],
    pub vehicle_yaw_deg: f64,
    pub vehicle_pitch_deg: f64,
    pub vehicle_roll_deg: f64,
    pub vehicle_half_extents: [f64; 3],
    pub vehicle_blocked: bool,
    /// `(ray_start, ray_end, state)` where `0 = ok`, `1 = unloaded`, `2 = scrape`.
    pub wheel_rays: Vec<([f64; 3], [f64; 3], u8)>,
    pub commander_cursor: Option<CommanderCursorOverlay>,
    pub open_door_bounds: Vec<([f64; 3], [f64; 3])>,
    pub io_pulse_points: Vec<[f64; 3]>,
    #[serde(default)]
    pub dynamic_models: Vec<PlaytestModelPlacement>,
}

impl Default for PlaytestOverlay {
    fn default() -> Self {
        Self {
            active: false,
            vehicle_hull_center: [0.0; 3],
            vehicle_yaw_deg: 0.0,
            vehicle_pitch_deg: 0.0,
            vehicle_roll_deg: 0.0,
            vehicle_half_extents: [0.0; 3],
            vehicle_blocked: false,
            wheel_rays: Vec::new(),
            commander_cursor: None,
            open_door_bounds: Vec::new(),
            io_pulse_points: Vec::new(),
            dynamic_models: Vec::new(),
        }
    }
}

/// Emits crisp 3D line geometry for the active Playtest overlay (vehicle OBB, suspension rays,
/// Commander footprint + ring, open door wireframes, and I/O pulse markers).
pub(crate) fn append_playtest_overlay(pt: &PlaytestOverlay, lines: &mut Vec<LineVertex>) {
    if !pt.active {
        return;
    }

    // 1. Oriented vehicle wireframe hull + nose chevron (fallback when no live 3D `.mdl` mesh).
    let center = DVec3::from_array(pt.vehicle_hull_center);
    let half = DVec3::from_array(pt.vehicle_half_extents);
    if pt.dynamic_models.is_empty()
        && center.is_finite()
        && half.is_finite()
        && half.x > 0.0
        && half.y > 0.0
        && half.z > 0.0
        && pt.vehicle_yaw_deg.is_finite()
        && pt.vehicle_pitch_deg.is_finite()
        && pt.vehicle_roll_deg.is_finite()
    {
        let col = if pt.vehicle_blocked {
            VEHICLE_BLOCKED_COLOR
        } else {
            VEHICLE_OK_COLOR
        };
        let rot = source_angle_matrix(
            -pt.vehicle_pitch_deg,
            90.0 - pt.vehicle_yaw_deg,
            pt.vehicle_roll_deg,
        );
        emit_oriented_box(center, half, rot, col, lines);
        // Forward direction chevron along local +X.
        let tip = center + rot * DVec3::new(half.x + 28.0, 0.0, 0.0);
        let wing_l = center + rot * DVec3::new(half.x - 10.0, 18.0, 0.0);
        let wing_r = center + rot * DVec3::new(half.x - 10.0, -18.0, 0.0);
        let tail = center + rot * DVec3::new(0.0, 0.0, 0.0);
        push_line(
            lines,
            tail.as_vec3().to_array(),
            tip.as_vec3().to_array(),
            col,
        );
        push_line(
            lines,
            tip.as_vec3().to_array(),
            wing_l.as_vec3().to_array(),
            col,
        );
        push_line(
            lines,
            tip.as_vec3().to_array(),
            wing_r.as_vec3().to_array(),
            col,
        );
    }

    // 2. Wheel suspension rays.
    for &(a_raw, b_raw, state) in &pt.wheel_rays {
        let a = DVec3::from_array(a_raw);
        let b = DVec3::from_array(b_raw);
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let col = match state {
            0 => WHEEL_OK_COLOR,
            1 => WHEEL_UNLOADED_COLOR,
            _ => WHEEL_SCRAPE_COLOR,
        };
        push_line(lines, a.as_vec3().to_array(), b.as_vec3().to_array(), col);
        let bp = b.as_vec3();
        let t = WHEEL_TICK_HU as f32;
        push_line(lines, [bp.x - t, bp.y, bp.z], [bp.x + t, bp.y, bp.z], col);
        push_line(lines, [bp.x, bp.y - t, bp.z], [bp.x, bp.y + t, bp.z], col);
    }

    // 3. Commander placement footprint + 8-point terrain ring.
    if let Some(cc) = &pt.commander_cursor {
        emit_commander_cursor(cc, lines);
    }

    // 4. Open `func_door` bounding volumes.
    for &(min_raw, max_raw) in &pt.open_door_bounds {
        let a = DVec3::from_array(min_raw);
        let b = DVec3::from_array(max_raw);
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        if let Ok(aabb) = Aabb::new(a.min(b), a.max(b)) {
            append_wire_aabb(aabb, OPEN_DOOR_COLOR, lines);
        }
    }

    // 5. Live Entity I/O pulse beacons (3D diamond crosshair).
    for &raw in &pt.io_pulse_points {
        let p = DVec3::from_array(raw);
        if !p.is_finite() {
            continue;
        }
        let pf = p.as_vec3();
        let r = IO_PULSE_RADIUS_HU as f32;
        push_line(
            lines,
            [pf.x - r, pf.y, pf.z],
            [pf.x + r, pf.y, pf.z],
            IO_PULSE_COLOR,
        );
        push_line(
            lines,
            [pf.x, pf.y - r, pf.z],
            [pf.x, pf.y + r, pf.z],
            IO_PULSE_COLOR,
        );
        push_line(
            lines,
            [pf.x, pf.y, pf.z - r],
            [pf.x, pf.y, pf.z + r],
            IO_PULSE_COLOR,
        );
        push_line(
            lines,
            [pf.x + r, pf.y, pf.z],
            [pf.x, pf.y + r, pf.z],
            IO_PULSE_COLOR,
        );
        push_line(
            lines,
            [pf.x, pf.y + r, pf.z],
            [pf.x - r, pf.y, pf.z],
            IO_PULSE_COLOR,
        );
        push_line(
            lines,
            [pf.x - r, pf.y, pf.z],
            [pf.x, pf.y - r, pf.z],
            IO_PULSE_COLOR,
        );
        push_line(
            lines,
            [pf.x, pf.y - r, pf.z],
            [pf.x + r, pf.y, pf.z],
            IO_PULSE_COLOR,
        );
    }
}

fn emit_commander_cursor(cc: &CommanderCursorOverlay, lines: &mut Vec<LineVertex>) {
    let pos = DVec3::from_array(cc.pos);
    let half = DVec3::from_array(cc.half_extents);
    if !pos.is_finite() || !half.is_finite() || !cc.yaw_deg.is_finite() {
        return;
    }
    let col = if cc.valid {
        COMMANDER_VALID_COLOR
    } else {
        COMMANDER_INVALID_COLOR
    };
    if half.x > 0.0 && half.y > 0.0 && half.z > 0.0 {
        let rot = source_angle_matrix(0.0, cc.yaw_deg, 0.0);
        emit_oriented_box(pos, half, rot, col, lines);
    }
    let lift = DVec3::new(0.0, 0.0, COMMANDER_LIFT_Z);
    let ring: Vec<DVec3> = cc
        .ring_points
        .iter()
        .copied()
        .map(DVec3::from_array)
        .collect();
    if ring.iter().all(|p| p.is_finite()) {
        for i in 0..8 {
            let a = ring[i] + lift;
            let b = ring[(i + 1) % 8] + lift;
            push_line(lines, a.as_vec3().to_array(), b.as_vec3().to_array(), col);
        }
    }
    let cross_r = half.x.max(half.y).clamp(16.0, 48.0) as f32;
    let c = (pos + lift).as_vec3();
    push_line(
        lines,
        [c.x - cross_r, c.y, c.z],
        [c.x + cross_r, c.y, c.z],
        col,
    );
    push_line(
        lines,
        [c.x, c.y - cross_r, c.z],
        [c.x, c.y + cross_r, c.z],
        col,
    );
}

fn emit_oriented_box(
    center: DVec3,
    half: DVec3,
    rot: glam::DMat3,
    color: [f32; 4],
    lines: &mut Vec<LineVertex>,
) {
    let corners = [
        DVec3::new(-half.x, -half.y, -half.z),
        DVec3::new(half.x, -half.y, -half.z),
        DVec3::new(half.x, half.y, -half.z),
        DVec3::new(-half.x, half.y, -half.z),
        DVec3::new(-half.x, -half.y, half.z),
        DVec3::new(half.x, -half.y, half.z),
        DVec3::new(half.x, half.y, half.z),
        DVec3::new(-half.x, half.y, half.z),
    ]
    .map(|local| (center + rot * local).as_vec3().to_array());
    for (i0, i1) in OBB_EDGES {
        push_line(lines, corners[i0], corners[i1], color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forward_tip_dir(yaw_deg: f64, pitch_deg: f64) -> DVec3 {
        let pt = PlaytestOverlay {
            active: true,
            vehicle_hull_center: [0.0, 0.0, 0.0],
            vehicle_yaw_deg: yaw_deg,
            vehicle_pitch_deg: pitch_deg,
            vehicle_roll_deg: 0.0,
            vehicle_half_extents: [50.0, 30.0, 20.0],
            ..Default::default()
        };
        let mut lines = Vec::new();
        append_playtest_overlay(&pt, &mut lines);
        let tip = DVec3::from_array(lines[25].position.map(f64::from));
        tip.normalize()
    }

    #[test]
    fn vehicle_playtest_overlay_matches_compass_yaw_and_positive_up_pitch() {
        let north = forward_tip_dir(0.0, 0.0);
        assert!(
            (north - DVec3::Y).length() < 1e-5,
            "yaw=0° -> +Y, got {north:?}"
        );

        let east = forward_tip_dir(90.0, 0.0);
        assert!(
            (east - DVec3::X).length() < 1e-5,
            "yaw=90° -> +X, got {east:?}"
        );

        let yaw30 = forward_tip_dir(30.0, 0.0);
        assert!(
            (yaw30.x - 0.5).abs() < 1e-5 && (yaw30.y - (3.0_f64.sqrt() * 0.5)).abs() < 1e-5,
            "yaw=30° -> 30° CW from +Y, got {yaw30:?}"
        );

        let climb = forward_tip_dir(0.0, 20.0);
        let expected_z = glam::DVec2::from_angle(20.0_f64.to_radians()).y;
        assert!(
            climb.y > 0.9 && (climb.z - expected_z).abs() < 1e-5,
            "pitch=+20° -> nose +Z up, got {climb:?}"
        );
    }
}
