//! Anti-aliased 2D sub-object overlays for Paket 4.1a:
//! - Vertex (`1`) & Edge (`2`) handles grouped via `vertex_columns_in_view` /
//!   `edge_columns_in_view`, showing a distinct double-ring halo + `×N` hover badge on stacked
//!   Ortho columns ("Spalten-Griff").
//! - Sleek `Perspective3D` mini-axis triad (`SubAxisX` coral, `SubAxisY` emerald, `SubAxisZ` blue)
//!   matching `pick_sub_axis_gizmo_in_view` pixel-for-pixel.
//! - Subtle vertical blue Z-guide line during `Shift+Drag` Z-lock or `SubAxis` drags.

use egui::{Color32, FontId, Painter, Pos2, Rect, Shape, Stroke, pos2, vec2};
use glam::DVec3;
use omni_session::Block;
use omni_view::{Camera, GizmoHandle, edge_columns_in_view, vertex_columns_in_view};

use crate::gui::gizmo_overlay_2d::{
    COL_GOLD, COL_SHADOW, COL_WHITE, COL_X, COL_Y, COL_Z, paint_sculpted_arrow_2d,
};
use crate::gui::gizmo_overlay_2d_cage::{
    COL_BEZEL, COL_PUCK_CYAN, paint_dashed_segment, project_clipped_segment_px, project_world_px,
    view_ray_dir_to,
};
use crate::gui::tools_drag_subobj::sub_triad_radius;

const COLLINEAR_AXIS_COS: f64 = 0.985;
const SUB_AXIS_START_FRAC: f64 = 0.10;
const SUB_AXIS_END_FRAC: f64 = 0.68;

/// Paints crisp anti-aliased diamond handles at every vertex column of `block` (`GizmoMode::Vertex`).
/// Stacked Ortho columns (`col.is_column`) draw with an outer double-ring halo and `×N` hover badge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_vertex_handles_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    block: &Block,
    active: Option<GizmoHandle>,
    selected_pts: Option<&[DVec3]>,
) {
    let Ok((verts, edges)) = block.unique_vertices_and_edges() else {
        return;
    };
    let Ok(bb) = block.bounds() else {
        return;
    };
    let center = bb.center();
    let (fwd, _, _) = camera.basis();

    let edge_stroke = Stroke::new(1.3, Color32::from_rgba_unmultiplied(112, 198, 255, 160));
    for &(a, b) in &edges {
        if let Some((pa, pb)) = project_clipped_segment_px(camera, rect, aspect, verts[a], verts[b])
        {
            painter.line_segment([pa, pb], edge_stroke);
        }
    }

    let columns = vertex_columns_in_view(camera, block);
    let mut nodes: Vec<(Pos2, bool, bool, bool, usize, f64)> = columns
        .iter()
        .filter_map(|col| {
            let pt = col.front_point;
            let px = project_world_px(camera, rect, aspect, pt)?;
            let is_active = active.is_some_and(
                |h| matches!(h, GizmoHandle::Vertex(idx) if col.indices.contains(&idx)),
            );
            let is_selected = selected_pts.is_some_and(|pts| {
                pts.iter()
                    .any(|&sp| col.points.iter().any(|&cp| cp.distance(sp) <= 0.5))
            });
            let outward = (pt - center).normalize_or_zero();
            let is_rear =
                !camera.kind.is_ortho() && view_ray_dir_to(camera, pt).dot(outward) > 0.12;
            let depth = (pt - camera.position).dot(fwd);
            Some((
                px,
                is_rear,
                is_active || is_selected,
                col.is_column,
                col.indices.len(),
                depth,
            ))
        })
        .collect();
    nodes.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| b.5.total_cmp(&a.5)));

    for (px, is_rear, is_active, is_col, count, _) in nodes {
        let r = if is_active {
            8.2
        } else if is_rear {
            5.4
        } else {
            6.4
        };
        if is_col {
            let halo_col = if is_active {
                COL_GOLD
            } else {
                Color32::from_rgba_unmultiplied(120, 212, 255, 220)
            };
            painter.circle_stroke(px, r + 4.4, Stroke::new(1.5, COL_SHADOW));
            painter.circle_stroke(px, r + 3.6, Stroke::new(1.35, halo_col));
        }
        let pts = vec![
            pos2(px.x, px.y - r),
            pos2(px.x + r, px.y),
            pos2(px.x, px.y + r),
            pos2(px.x - r, px.y),
        ];
        if is_active {
            painter.circle_filled(
                px,
                r + 4.5,
                Color32::from_rgba_unmultiplied(255, 213, 79, 64),
            );
            painter.add(Shape::convex_polygon(
                pts,
                COL_GOLD,
                Stroke::new(1.8, COL_WHITE),
            ));
            if is_col && count >= 2 {
                paint_column_count_badge(painter, px + vec2(r + 12.0, -(r + 6.0)), count);
            }
        } else if is_rear {
            painter.add(Shape::convex_polygon(
                pts,
                Color32::from_rgba_unmultiplied(90, 188, 255, 92),
                Stroke::new(1.4, Color32::from_rgba_unmultiplied(235, 245, 255, 200)),
            ));
        } else {
            painter.circle_filled(px, r + 1.5, COL_SHADOW);
            painter.add(Shape::convex_polygon(
                pts,
                COL_WHITE,
                Stroke::new(1.6, COL_PUCK_CYAN),
            ));
        }
    }
}

/// Paints crisp anti-aliased oriented capsule handles at every edge column of `block` (`GizmoMode::Edge`).
/// Stacked or end-on Ortho edge columns show a double-ring halo and `×N` badge on hover.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_edge_handles_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    block: &Block,
    active: Option<GizmoHandle>,
    selected_pts: Option<&[DVec3]>,
    gizmo_radius: f64,
) {
    let Ok(bb) = block.bounds() else {
        return;
    };
    let center = bb.center();
    let (fwd, _, _) = camera.basis();

    let columns = edge_columns_in_view(camera, block);
    let mut items = Vec::with_capacity(columns.len());
    for col in &columns {
        let pa_w = col.front_a;
        let pb_w = col.front_b;
        let mid_w = (pa_w + pb_w) * 0.5;
        let line_px = project_clipped_segment_px(camera, rect, aspect, pa_w, pb_w);
        let mid_px = project_world_px(camera, rect, aspect, mid_w);
        if line_px.is_none() && mid_px.is_none() {
            continue;
        }
        let edge_delta = pb_w - pa_w;
        let edge_len = edge_delta.length();
        let tangent_px = mid_px.and_then(|m| {
            if edge_len <= 1e-4 {
                return None;
            }
            let step = (edge_len * 0.15).min(gizmo_radius * 0.25).max(1.0);
            let dir_w = edge_delta / edge_len;
            let p_plus = project_world_px(camera, rect, aspect, mid_w + dir_w * step)?;
            let v = p_plus - m;
            (v.length_sq() >= 1.0).then(|| v.normalized())
        });
        let is_active = active.is_some_and(
            |h| matches!(h, GizmoHandle::Edge(idx) if col.edge_indices.contains(&idx)),
        );
        let is_selected = selected_pts.is_some_and(|pts| {
            pts.iter()
                .all(|&sp| col.endpoints.iter().any(|&cp| cp.distance(sp) <= 0.5))
                && !pts.is_empty()
        });
        let outward = (mid_w - center).normalize_or_zero();
        let is_rear = !camera.kind.is_ortho() && view_ray_dir_to(camera, mid_w).dot(outward) > 0.12;
        let depth = (mid_w - camera.position).dot(fwd);
        items.push((
            line_px,
            mid_px,
            tangent_px,
            is_rear,
            is_active || is_selected,
            col.is_column,
            col.edge_indices
                .len()
                .max(if col.is_column { 2 } else { 1 }),
            depth,
        ));
    }
    items.sort_by(|a, b| a.4.cmp(&b.4).then_with(|| b.7.total_cmp(&a.7)));

    for (line_px, mid_px, tangent_px, is_rear, is_active, is_col, count, _) in items {
        let line_col = if is_active {
            COL_GOLD
        } else if is_rear {
            Color32::from_rgba_unmultiplied(112, 198, 255, 96)
        } else {
            Color32::from_rgba_unmultiplied(112, 198, 255, 190)
        };
        if let Some((pa, pb)) = line_px {
            if is_active {
                painter.line_segment([pa, pb], Stroke::new(5.0, COL_SHADOW));
            }
            painter.line_segment(
                [pa, pb],
                Stroke::new(if is_active { 2.8 } else { 1.4 }, line_col),
            );
        }

        let Some(mid) = mid_px else {
            continue;
        };
        if is_col {
            let halo_col = if is_active {
                COL_GOLD
            } else {
                Color32::from_rgba_unmultiplied(120, 212, 255, 220)
            };
            painter.circle_stroke(mid, 9.8, Stroke::new(1.5, COL_SHADOW));
            painter.circle_stroke(mid, 8.9, Stroke::new(1.3, halo_col));
        }
        let Some(dir) = tangent_px else {
            let r = if is_active { 6.2 } else { 4.2 };
            painter.circle_filled(mid, r + 1.2, COL_BEZEL);
            painter.circle_filled(
                mid,
                r,
                if is_active {
                    COL_GOLD
                } else if is_rear {
                    Color32::from_rgba_unmultiplied(60, 196, 255, 118)
                } else {
                    COL_PUCK_CYAN
                },
            );
            if is_active && is_col && count >= 2 {
                paint_column_count_badge(painter, mid + vec2(16.0, -12.0), count);
            }
            continue;
        };
        let half_len = if is_active { 9.5 } else { 7.0 };
        let p0 = mid - dir * half_len;
        let p1 = mid + dir * half_len;
        if is_active {
            painter.line_segment(
                [p0, p1],
                Stroke::new(10.5, Color32::from_rgba_unmultiplied(255, 213, 79, 68)),
            );
            painter.line_segment([p0, p1], Stroke::new(7.4, COL_BEZEL));
            painter.line_segment([p0, p1], Stroke::new(5.0, COL_GOLD));
            painter.circle_filled(mid, 2.0, COL_WHITE);
            if is_col && count >= 2 {
                paint_column_count_badge(painter, mid + vec2(16.0, -12.0), count);
            }
        } else if is_rear {
            painter.line_segment(
                [p0, p1],
                Stroke::new(6.0, Color32::from_rgba_unmultiplied(12, 16, 24, 120)),
            );
            painter.line_segment(
                [p0, p1],
                Stroke::new(3.8, Color32::from_rgba_unmultiplied(60, 196, 255, 118)),
            );
        } else {
            painter.line_segment([p0, p1], Stroke::new(7.0, COL_BEZEL));
            painter.line_segment([p0, p1], Stroke::new(4.4, COL_PUCK_CYAN));
            painter.circle_filled(mid, 1.8, COL_WHITE);
        }
    }
}

/// Paints the compact `Perspective3D` sub-element mini-axis triad (`SubAxisX`, `SubAxisY`,
/// `SubAxisZ`) matching `pick_sub_axis_gizmo_in_view` pixel-for-pixel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_sub_axis_triad_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    anchor: DVec3,
    pane_h_px: f64,
    active: Option<GizmoHandle>,
) {
    let r = sub_triad_radius(camera, anchor, pane_h_px).clamp(14.0, 2400.0);
    let ray_dir = view_ray_dir_to(camera, anchor);
    let (fwd, _, _) = camera.basis();
    let mut axes = [
        (GizmoHandle::SubAxisX, DVec3::X, "X", COL_X),
        (GizmoHandle::SubAxisY, DVec3::Y, "Y", COL_Y),
        (GizmoHandle::SubAxisZ, DVec3::Z, "Z", COL_Z),
    ];
    axes.sort_by(|a, b| {
        let a_act = active == Some(a.0);
        let b_act = active == Some(b.0);
        if a_act != b_act {
            return a_act.cmp(&b_act);
        }
        let da = (anchor + a.1 * (r * SUB_AXIS_END_FRAC) - camera.position).dot(fwd);
        let db = (anchor + b.1 * (r * SUB_AXIS_END_FRAC) - camera.position).dot(fwd);
        db.total_cmp(&da)
    });

    for (handle, dir, label, base_col) in axes {
        if ray_dir.dot(dir).abs() > COLLINEAR_AXIS_COS {
            continue;
        }
        let Some(p0) = project_world_px(
            camera,
            rect,
            aspect,
            anchor + dir * (r * SUB_AXIS_START_FRAC),
        ) else {
            continue;
        };
        let Some(p1) =
            project_world_px(camera, rect, aspect, anchor + dir * (r * SUB_AXIS_END_FRAC))
        else {
            continue;
        };
        let is_active = active == Some(handle);
        let col = if is_active { COL_GOLD } else { base_col };
        paint_sculpted_arrow_2d(painter, p0, p1, col, is_active, Some(label));
    }

    if let Some(c_px) = project_world_px(camera, rect, aspect, anchor) {
        painter.circle_filled(c_px, 4.2, COL_SHADOW);
        painter.circle_filled(c_px, 2.8, COL_WHITE);
    }
}

/// Paints a crisp dashed world-axis guide line during `SubAxis` or `Shift+Drag` Z-lock drags.
pub(crate) fn paint_axis_lock_guide_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    anchor: DVec3,
    axis: DVec3,
) {
    let ax = axis.abs();
    let col = if ax.x > 0.7 {
        COL_X
    } else if ax.y > 0.7 {
        COL_Y
    } else {
        COL_Z
    };
    let ext = 512.0;
    if let Some((pa, pb)) = project_clipped_segment_px(
        camera,
        rect,
        aspect,
        anchor - axis * ext,
        anchor + axis * ext,
    ) {
        paint_dashed_segment(
            painter,
            pa,
            pb,
            6.0,
            4.5,
            Stroke::new(
                1.6,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 210),
            ),
        );
    }
}

fn paint_column_count_badge(painter: &Painter, center: Pos2, count: usize) {
    let text = format!("×{count}");
    let font = FontId::monospace(9.5);
    let galley = painter.layout_no_wrap(text, font, COL_WHITE);
    let pad = vec2(4.0, 1.5);
    let badge = Rect::from_center_size(center, galley.size() + pad * 2.0);
    painter.rect_filled(badge, egui::CornerRadius::same(4), COL_BEZEL);
    painter.rect_stroke(
        badge,
        egui::CornerRadius::same(4),
        Stroke::new(1.0, COL_GOLD),
        egui::StrokeKind::Inside,
    );
    painter.galley(badge.min + pad, galley, COL_WHITE);
}
