//! Beginner-friendly `Block (B)` shape preset math (`Block / Wall / Floor / Room`) shared 1:1
//! between live drag preview (`box_preview`) and atomic command commit (`Command::Block` /
//! `Command::Room`).

use glam::DVec3;
use omni_session::{Aabb, BlockSpec, Command, PositionSpec, Session};
use omni_view::Camera;

use crate::gui::state::{BlockShapePreset, EditorUiState};
use crate::gui::tools_helpers::{compute_draw_box_bounds, project_draw_box_point};

/// Resolved drag outcome shared by live 3D preview and command commit.
#[derive(Debug, Clone)]
pub(crate) enum DrawBoxPlan {
    Block {
        bounds: Aabb,
    },
    Room {
        origin: DVec3,
        interior_size: [f64; 3],
        wall_thickness: f64,
        outer_bounds: Aabb,
        valid_drag: bool,
    },
}

impl DrawBoxPlan {
    pub(crate) fn preview_bounds(&self) -> Option<Aabb> {
        match self {
            Self::Block { bounds } => {
                let sz = bounds.size();
                (sz.x >= 1.0 && sz.y >= 1.0 && sz.z >= 1.0).then_some(*bounds)
            }
            Self::Room {
                outer_bounds,
                valid_drag,
                ..
            } => (*valid_drag).then_some(*outer_bounds),
        }
    }
}

/// Computes exact preview & commit geometry for the active `BlockShapePreset`.
pub(crate) fn plan_draw_box(
    start: DVec3,
    end: DVec3,
    work_normal: DVec3,
    ui_state: &EditorUiState,
) -> DrawBoxPlan {
    match ui_state.block_preset {
        BlockShapePreset::Block => {
            let depth = f64::from(ui_state.block_height_hu.clamp(1, 2048));
            DrawBoxPlan::Block {
                bounds: compute_draw_box_bounds(start, end, work_normal, depth),
            }
        }
        BlockShapePreset::Floor => {
            let thickness = f64::from(ui_state.block_thickness_hu.clamp(1, 512));
            DrawBoxPlan::Block {
                bounds: compute_draw_box_bounds(start, end, work_normal, thickness),
            }
        }
        BlockShapePreset::Wall => DrawBoxPlan::Block {
            bounds: compute_wall_bounds(start, end, work_normal, ui_state),
        },
        BlockShapePreset::Room => compute_room_plan(start, end, work_normal, ui_state),
        BlockShapePreset::Polygon => DrawBoxPlan::Block {
            bounds: Aabb {
                min: start,
                max: start,
            },
        },
    }
}

/// Computes live `box_preview` bounds during an active `DrawBox` drag (exact 1:1 parity with commit).
pub(crate) fn preview_draw_box_bounds(
    start_world: DVec3,
    work_normal: DVec3,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    ctrl: bool,
) -> Option<Aabb> {
    let grid = f64::from(ui_state.grid_size);
    let cur = project_draw_box_point(camera, norm, aspect, start_world, work_normal, grid, ctrl)?;
    plan_draw_box(start_world, cur, work_normal, ui_state).preview_bounds()
}

/// Commits the dragged shape atomically via `Session::apply` (1 undo step, even for 6-brush Rooms).
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_draw_box_drag(
    start_world: DVec3,
    work_normal: DVec3,
    session: &mut Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    ctrl: bool,
) -> Result<bool, String> {
    let grid = f64::from(ui_state.grid_size);
    let Some(end_world) =
        project_draw_box_point(camera, norm, aspect, start_world, work_normal, grid, ctrl)
    else {
        return Ok(false);
    };
    let plan = plan_draw_box(start_world, end_world, work_normal, ui_state);
    match plan {
        DrawBoxPlan::Block { bounds } => {
            let size = bounds.size();
            if size.x < 1.0 || size.y < 1.0 || size.z < 1.0 {
                return Ok(false);
            }
            let summary = session
                .apply(&[Command::Block {
                    name: None,
                    shape: BlockSpec::Bounds {
                        min: PositionSpec::Absolute(bounds.min.to_array()),
                        max: PositionSpec::Absolute(bounds.max.to_array()),
                        material: Some(ui_state.active_material.clone()),
                    },
                }])
                .map_err(|e| e.to_string())?;
            if let Some(id) = summary.created_ids.first() {
                session.set_selection(vec![id.clone()]);
            }
            Ok(true)
        }
        DrawBoxPlan::Room {
            origin,
            interior_size,
            wall_thickness,
            valid_drag,
            ..
        } => {
            if !valid_drag {
                return Ok(false);
            }
            let mat = Some(ui_state.active_material.clone());
            let summary = session
                .apply(&[Command::Room {
                    name: None,
                    origin: PositionSpec::Absolute(origin.to_array()),
                    size: interior_size,
                    wall_thickness,
                    wall_material: mat.clone(),
                    floor_material: mat.clone(),
                    ceiling_material: mat,
                }])
                .map_err(|e| e.to_string())?;
            if !summary.created_ids.is_empty() {
                session.set_selection(summary.created_ids);
            }
            Ok(true)
        }
    }
}

fn compute_wall_bounds(
    start: DVec3,
    end: DVec3,
    work_normal: DVec3,
    ui_state: &EditorUiState,
) -> Aabb {
    let h = f64::from(ui_state.block_height_hu.clamp(8, 2048));
    let t = f64::from(ui_state.block_thickness_hu.clamp(2, 512));
    if work_normal.z.abs() <= 0.5 {
        return compute_draw_box_bounds(start, end, work_normal, t);
    }
    let dx = (end.x - start.x).abs();
    let dy = (end.y - start.y).abs();
    let (min_x, max_x, min_y, max_y) = if dx >= dy {
        let (y0, y1) = if end.y < start.y {
            (start.y - t, start.y)
        } else {
            (start.y, start.y + t)
        };
        (start.x.min(end.x), start.x.max(end.x), y0, y1)
    } else {
        let (x0, x1) = if end.x < start.x {
            (start.x - t, start.x)
        } else {
            (start.x, start.x + t)
        };
        (x0, x1, start.y.min(end.y), start.y.max(end.y))
    };
    let (min_z, max_z) = if work_normal.z >= 0.0 {
        (start.z, start.z + h)
    } else {
        (start.z - h, start.z)
    };
    Aabb {
        min: DVec3::new(min_x, min_y, min_z),
        max: DVec3::new(max_x, max_y, max_z),
    }
}

fn directed_span(start: f64, end: f64, min_outer: f64) -> (f64, f64, f64) {
    let raw = (end - start).abs();
    let outer = raw.max(min_outer);
    if end < start {
        (start - outer, outer, raw)
    } else {
        (start, outer, raw)
    }
}

fn compute_room_plan(
    start: DVec3,
    end: DVec3,
    work_normal: DVec3,
    ui_state: &EditorUiState,
) -> DrawBoxPlan {
    let h_cfg = f64::from(ui_state.block_height_hu.clamp(64, 2048));
    let t = f64::from(ui_state.block_thickness_hu.clamp(4, 128));
    let min_xy_outer = 2.0 * t + 32.0;
    let min_z_outer = 2.0 * t + 64.0;

    let (origin, interior, valid_drag) = if work_normal.z.abs() > 0.5 {
        let (min_x, outer_x, dx) = directed_span(start.x, end.x, min_xy_outer);
        let (min_y, outer_y, dy) = directed_span(start.y, end.y, min_xy_outer);
        let w = (outer_x - 2.0 * t).max(32.0);
        let d = (outer_y - 2.0 * t).max(32.0);
        let oz = if work_normal.z >= 0.0 {
            start.z + t
        } else {
            start.z - h_cfg - t
        };
        (
            DVec3::new(min_x + t, min_y + t, oz),
            [w, d, h_cfg],
            dx >= 1.0 && dy >= 1.0,
        )
    } else if work_normal.y.abs() > 0.5 {
        let (min_x, outer_x, dx) = directed_span(start.x, end.x, min_xy_outer);
        let (min_z, outer_z, dz) = directed_span(start.z, end.z, min_z_outer);
        let w = (outer_x - 2.0 * t).max(32.0);
        let h = (outer_z - 2.0 * t).max(64.0);
        let d = h_cfg;
        let oy = if work_normal.y >= 0.0 {
            start.y + t
        } else {
            start.y - d - t
        };
        (
            DVec3::new(min_x + t, oy, min_z + t),
            [w, d, h],
            dx >= 1.0 && dz >= 1.0,
        )
    } else {
        let (min_y, outer_y, dy) = directed_span(start.y, end.y, min_xy_outer);
        let (min_z, outer_z, dz) = directed_span(start.z, end.z, min_z_outer);
        let d = (outer_y - 2.0 * t).max(32.0);
        let h = (outer_z - 2.0 * t).max(64.0);
        let w = h_cfg;
        let ox = if work_normal.x >= 0.0 {
            start.x + t
        } else {
            start.x - w - t
        };
        (
            DVec3::new(ox, min_y + t, min_z + t),
            [w, d, h],
            dy >= 1.0 && dz >= 1.0,
        )
    };

    // Exact outer AABB matching `omni_commands::exec::exec_room` (floor at `oz-t..oz`, ceiling `oz+h..oz+h+t`).
    let outer_bounds = Aabb {
        min: DVec3::new(origin.x - t, origin.y - t, origin.z - t),
        max: DVec3::new(
            origin.x + interior[0] + t,
            origin.y + interior[1] + t,
            origin.z + interior[2] + t,
        ),
    };
    DrawBoxPlan::Room {
        origin,
        interior_size: interior,
        wall_thickness: t,
        outer_bounds,
        valid_drag,
    }
}
