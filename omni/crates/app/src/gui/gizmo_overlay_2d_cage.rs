//! Anti-aliased 2D Smart Block-Cage face-resize puck overlays (front vivid, rear translucent X-ray
//! clickable through the box, hovered/dragged studio gold with mini directional pull chevrons).

use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, pos2, vec2};
use glam::DVec3;
use omni_session::Block;
use omni_view::{
    Camera, FACE_COLLINEAR_COS, GizmoHandle, face_resize_handle_pos, project_world_to_norm,
};

use crate::gui::gizmo_overlay_2d::{COL_GOLD, COL_WHITE};

pub(crate) const COL_PUCK_CYAN: Color32 = Color32::from_rgb(0x3C, 0xC4, 0xFF);
const COL_PUCK_SHEEN: Color32 = Color32::from_rgb(0xE0, 0xF7, 0xFF);
pub(crate) const COL_BEZEL: Color32 = Color32::from_rgba_premultiplied(14, 18, 26, 224);

/// Draw layer split so rear/through-box pucks sit cleanly behind the Move Gizmo while front pucks
/// and the hovered/active gold puck sit crisp on top.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FaceCageLayer {
    RearOnly,
    FrontAndActive,
}

/// Projects `world` into viewport pixel coordinates within `rect` (wide numerical bound; final
/// clipping is handled crisply by `painter.with_clip_rect(pane_rect)`).
pub(crate) fn project_world_px(
    camera: &Camera,
    rect: Rect,
    aspect: f64,
    world: DVec3,
) -> Option<Pos2> {
    let norm = project_world_to_norm(camera, world, aspect)?;
    if norm[0] < -6.0 || norm[0] > 7.0 || norm[1] < -6.0 || norm[1] > 7.0 {
        return None;
    }
    Some(pos2(
        rect.left() + (norm[0] as f32) * rect.width(),
        rect.top() + (norm[1] as f32) * rect.height(),
    ))
}

/// Clips a 3D line segment against the camera near plane in Perspective3D so long edges with one
/// endpoint behind the camera still render cleanly up to the viewport border.
pub(crate) fn project_clipped_segment_px(
    camera: &Camera,
    rect: Rect,
    aspect: f64,
    mut a: DVec3,
    mut b: DVec3,
) -> Option<(Pos2, Pos2)> {
    if !camera.kind.is_ortho() {
        let (fwd, _, _) = camera.basis();
        let near = camera.near + 0.5;
        let da = (a - camera.position).dot(fwd) - near;
        let db = (b - camera.position).dot(fwd) - near;
        if da < 0.0 && db < 0.0 {
            return None;
        }
        if da < 0.0 {
            let t = da / (da - db);
            a = a.lerp(b, t);
        } else if db < 0.0 {
            let t = db / (db - da);
            b = b.lerp(a, t);
        }
    }
    Some((
        project_world_px(camera, rect, aspect, a)?,
        project_world_px(camera, rect, aspect, b)?,
    ))
}

/// Unit viewing ray direction from `camera` toward `world` (supports both Perspective & Ortho).
pub(crate) fn view_ray_dir_to(camera: &Camera, world: DVec3) -> DVec3 {
    if camera.kind.is_ortho() {
        camera.basis().0.normalize_or_zero()
    } else {
        (world - camera.position).normalize_or_zero()
    }
}

/// Paints the 6 (or N) Smart Block-Cage face-resize handles for `layer`, with depth cueing so
/// rear faces read as translucent X-ray pucks that snap vivid gold when hovered through the box.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_face_cage_handles_2d(
    painter: &Painter,
    rect: Rect,
    camera: &Camera,
    aspect: f64,
    block: &Block,
    active: Option<GizmoHandle>,
    face_resize_preview: Option<(usize, f64)>,
    gizmo_radius: f64,
    layer: FaceCageLayer,
) {
    let Ok(rec) = block.reconstruct() else {
        return;
    };
    let Ok(bb) = block.bounds() else {
        return;
    };
    let block_center = bb.center();
    let (fwd, _, _) = camera.basis();

    struct PuckDraw {
        anchor_px: Option<Pos2>,
        center_px: Pos2,
        pull_tip_px: Option<Pos2>,
        has_tether: bool,
        is_rear: bool,
        is_active: bool,
        depth: f64,
    }

    let mut draws = Vec::with_capacity(rec.faces.len());
    for rf in &rec.faces {
        if rf.vertices.len() < 3 {
            continue;
        }
        let n = rf.normal_out.normalize_or_zero();
        if n.length_squared() < 0.5 {
            continue;
        }
        let inv = 1.0 / (rf.vertices.len() as f64);
        let base_center = rf.vertices.iter().copied().sum::<DVec3>() * inv;
        let shift = face_resize_preview
            .filter(|(idx, _)| *idx == rf.face_index)
            .map_or(0.0, |(_, d)| d);
        let face_anchor = base_center + n * shift;
        let handle_pos =
            face_resize_handle_pos(block_center, base_center, n, gizmo_radius) + n * shift;

        let ray_dir = view_ray_dir_to(camera, handle_pos);
        let cos_ang = ray_dir.dot(n);
        if cos_ang.abs() > FACE_COLLINEAR_COS {
            continue;
        }
        let is_active = active == Some(GizmoHandle::FaceResize(rf.face_index));
        let is_rear = !camera.kind.is_ortho() && cos_ang > 0.08;
        match layer {
            FaceCageLayer::RearOnly if !is_rear || is_active => continue,
            FaceCageLayer::FrontAndActive if is_rear && !is_active => continue,
            _ => {}
        }

        let Some(center_px) = project_world_px(camera, rect, aspect, handle_pos) else {
            continue;
        };
        let has_tether = handle_pos.distance(face_anchor) > 4.0;
        let anchor_px = has_tether
            .then(|| project_world_px(camera, rect, aspect, face_anchor))
            .flatten();
        let pull_tip_px = is_active
            .then(|| project_world_px(camera, rect, aspect, handle_pos + n * (gizmo_radius * 0.24)))
            .flatten();
        let depth = (handle_pos - camera.position).dot(fwd);
        draws.push(PuckDraw {
            anchor_px,
            center_px,
            pull_tip_px,
            has_tether,
            is_rear,
            is_active,
            depth,
        });
    }

    // Painter's algorithm: farther pucks first, active gold puck strictly on top.
    draws.sort_by(|a, b| {
        if a.is_active != b.is_active {
            return a.is_active.cmp(&b.is_active);
        }
        b.depth.total_cmp(&a.depth)
    });

    for d in draws {
        // Subtle dashed/hairline tether back to face center when cleared past Move Arrow or hub.
        if d.has_tether
            && let Some(a_px) = d.anchor_px
        {
            let tether_col = if d.is_active {
                Color32::from_rgba_unmultiplied(255, 213, 79, 215)
            } else if d.is_rear {
                Color32::from_rgba_unmultiplied(150, 215, 255, 110)
            } else {
                Color32::from_rgba_unmultiplied(180, 228, 255, 165)
            };
            paint_dashed_segment(
                painter,
                a_px,
                d.center_px,
                4.0,
                3.5,
                Stroke::new(1.25, tether_col),
            );
            painter.circle_filled(a_px, 2.3, tether_col);
        }

        if d.is_active {
            let r = 8.4;
            painter.circle_filled(
                d.center_px,
                r + 5.0,
                Color32::from_rgba_unmultiplied(255, 213, 79, 68),
            );
            painter.circle_filled(d.center_px, r + 1.4, COL_BEZEL);
            painter.circle_filled(d.center_px, r, COL_GOLD);
            painter.circle_stroke(d.center_px, r, Stroke::new(1.9, COL_WHITE));
            painter.circle_filled(d.center_px, 2.2, Color32::from_rgb(0x18, 0x1C, 0x24));

            if let Some(tip) = d.pull_tip_px {
                paint_pull_chevrons(painter, d.center_px, tip, r + 4.5);
            }
        } else if d.is_rear {
            // Sleek translucent X-ray puck for rear/occluded faces clickable through the box!
            let r = 5.8;
            painter.circle_stroke(
                d.center_px,
                r + 0.9,
                Stroke::new(2.2, Color32::from_rgba_unmultiplied(10, 14, 22, 118)),
            );
            painter.circle_filled(
                d.center_px,
                r,
                Color32::from_rgba_unmultiplied(60, 196, 255, 84),
            );
            painter.circle_stroke(
                d.center_px,
                r,
                Stroke::new(1.5, Color32::from_rgba_unmultiplied(230, 244, 255, 205)),
            );
            painter.circle_filled(
                d.center_px,
                1.9,
                Color32::from_rgba_unmultiplied(235, 248, 255, 220),
            );
        } else {
            // Crisp vivid front-facing Studio Puck with dark shadow halo, white rim, cyan core & sheen.
            let r = 6.5;
            painter.circle_filled(
                d.center_px,
                r + 2.4,
                Color32::from_rgba_unmultiplied(8, 12, 20, 140),
            );
            painter.circle_filled(d.center_px, r + 0.8, COL_BEZEL);
            painter.circle_filled(d.center_px, r, COL_PUCK_CYAN);
            painter.circle_filled(d.center_px + vec2(-1.2, -1.2), r * 0.36, COL_PUCK_SHEEN);
            painter.circle_stroke(d.center_px, r, Stroke::new(1.65, COL_WHITE));
        }
    }
}

fn paint_pull_chevrons(painter: &Painter, origin: Pos2, tip: Pos2, offset_px: f32) {
    let delta = tip - origin;
    let len = delta.length();
    if len < 3.0 {
        return;
    }
    let dir = delta / len;
    let perp = vec2(-dir.y, dir.x);
    let chev = |base: Pos2, d: egui::Vec2| {
        let p_tip = base + d * 5.0;
        let p_l = base + perp * 4.2;
        let p_r = base - perp * 4.2;
        painter.add(Shape::line(
            vec![p_l, p_tip, p_r],
            Stroke::new(2.0, COL_GOLD),
        ));
    };
    chev(origin + dir * offset_px, dir);
    chev(origin - dir * offset_px, -dir);
}

pub(crate) fn paint_dashed_segment(
    painter: &Painter,
    a: Pos2,
    b: Pos2,
    dash: f32,
    gap: f32,
    stroke: Stroke,
) {
    let delta = b - a;
    let len = delta.length();
    if len < 2.0 {
        return;
    }
    let dir = delta / len;
    let mut t = 0.0;
    while t < len {
        let t_end = (t + dash).min(len);
        painter.line_segment([a + dir * t, a + dir * t_end], stroke);
        t += dash + gap;
    }
}
