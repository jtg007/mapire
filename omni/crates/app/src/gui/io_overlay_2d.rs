//! 3D-projected Entity I/O arrow overlays rendered over 3D and Ortho viewports using `glam` math.

use std::collections::BTreeSet;

use egui::{
    Color32, CornerRadius, FontId, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, pos2, vec2,
};
use glam::{DVec2, DVec3};
use omni_session::{Entity, Map, Session};
use omni_view::Camera;

use crate::gui::gizmo_overlay_2d_cage::{project_clipped_segment_px, project_world_px};
use crate::gui::inspector_cards::entity_center;

const COL_VALID: Color32 = Color32::from_rgb(0x2D, 0xD4, 0xBF);
const COL_VALID_DIM: Color32 = Color32::from_rgba_premultiplied(0x2D, 0xD4, 0xBF, 0x99);
const COL_BROKEN: Color32 = Color32::from_rgb(0xF8, 0x71, 0x71);
const COL_LABEL_BG: Color32 = Color32::from_rgba_premultiplied(0x10, 0x16, 0x1F, 0xE6);

/// Paints crisp directional I/O arrows across `pane_rect` for valid (cyan-green) and broken
/// (red) entity connections, adding midpoint `Output -> Input` label chips for selected entities.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_io_arrows_overlay(
    painter: &Painter,
    pane_rect: Rect,
    camera: &Camera,
    aspect: f64,
    session: &Session,
    hidden: &BTreeSet<String>,
    show_all: bool,
) {
    if pane_rect.width() < 24.0 || pane_rect.height() < 24.0 {
        return;
    }
    let map = session.map();
    let sel = session.selection_set();
    let selected_only = !show_all;

    for ent in &map.entities {
        if ent.connections.is_empty() || hidden.contains(&ent.id) {
            continue;
        }
        let is_selected_src = sel.contains(&ent.id);
        let src_pos = entity_center(ent);

        for conn in &ent.connections {
            let targets = resolve_target_entities(map, ent, &conn.target);
            let is_selected_edge = is_selected_src || targets.iter().any(|t| sel.contains(&t.id));
            if selected_only && !is_selected_edge {
                continue;
            }

            if targets.is_empty() {
                if !is_special_target(&conn.target) {
                    draw_broken_marker(
                        painter,
                        pane_rect,
                        camera,
                        aspect,
                        src_pos,
                        &conn.target,
                        is_selected_edge,
                    );
                }
                continue;
            }

            let col = if is_selected_edge {
                COL_VALID
            } else {
                COL_VALID_DIM
            };
            let stroke_w = if is_selected_edge { 1.9 } else { 1.1 };

            for dst in targets {
                if hidden.contains(&dst.id) {
                    continue;
                }
                let dst_pos = entity_center(dst);
                if (dst_pos - src_pos).length_squared() < 1.0 {
                    draw_self_loop_badge(
                        painter,
                        pane_rect,
                        camera,
                        aspect,
                        src_pos,
                        &format!("{} -> {}", conn.output, conn.input),
                        is_selected_edge,
                    );
                    continue;
                }
                let Some((p0, p1)) =
                    project_clipped_segment_px(camera, pane_rect, aspect, src_pos, dst_pos)
                else {
                    continue;
                };
                painter.line_segment([p0, p1], Stroke::new(stroke_w, col));
                paint_arrowhead(
                    painter,
                    p0,
                    p1,
                    col,
                    if is_selected_edge { 8.5 } else { 6.5 },
                );

                if is_selected_edge {
                    let mid = pos2((p0.x + p1.x) * 0.5, (p0.y + p1.y) * 0.5);
                    if pane_rect.contains(mid) {
                        let lbl = format!("{} -> {}", conn.output, conn.input);
                        paint_edge_chip(painter, mid, &lbl, col);
                    }
                }
            }
        }
    }
}

fn resolve_target_entities<'a>(map: &'a Map, source: &'a Entity, target: &str) -> Vec<&'a Entity> {
    let t = target.trim();
    if t.is_empty() {
        return Vec::new();
    }
    if t.eq_ignore_ascii_case("!self") {
        return vec![source];
    }
    if is_special_target(t) {
        return Vec::new();
    }
    if let Some(prefix) = t.strip_suffix('*') {
        let low = prefix.to_ascii_lowercase();
        return map
            .entities
            .iter()
            .filter(|e| entity_matches_prefix(e, &low))
            .collect();
    }
    map.entities
        .iter()
        .filter(|e| entity_matches_exact(e, t))
        .collect()
}

fn is_special_target(target: &str) -> bool {
    target.trim().starts_with('!')
}

fn entity_matches_exact(ent: &Entity, target: &str) -> bool {
    if ent.id.eq_ignore_ascii_case(target) {
        return true;
    }
    if ent
        .properties
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("targetname") && v.trim().eq_ignore_ascii_case(target))
    {
        return true;
    }
    ent.name
        .as_deref()
        .is_some_and(|n| n.trim().eq_ignore_ascii_case(target))
}

fn entity_matches_prefix(ent: &Entity, prefix_low: &str) -> bool {
    if prefix_low.is_empty() {
        return false;
    }
    if ent.properties.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("targetname")
            && v.trim().to_ascii_lowercase().starts_with(prefix_low)
    }) {
        return true;
    }
    ent.name
        .as_deref()
        .is_some_and(|n| n.trim().to_ascii_lowercase().starts_with(prefix_low))
}

/// Paints a crisp filled triangle arrowhead using `glam::DVec2` (zero stdlib float trig).
fn paint_arrowhead(painter: &Painter, from: Pos2, to: Pos2, color: Color32, size: f32) {
    let delta = DVec2::new(f64::from(to.x - from.x), f64::from(to.y - from.y));
    let len = delta.length();
    if len < 6.0 {
        return;
    }
    let dir = delta / len;
    let perp = DVec2::new(-dir.y, dir.x);
    let sz = f64::from(size);
    let base = DVec2::new(f64::from(to.x), f64::from(to.y)) - dir * sz;
    let wing_l = base + perp * (sz * 0.48);
    let wing_r = base - perp * (sz * 0.48);
    painter.add(Shape::convex_polygon(
        vec![
            to,
            pos2(wing_l.x as f32, wing_l.y as f32),
            pos2(wing_r.x as f32, wing_r.y as f32),
        ],
        color,
        Stroke::NONE,
    ));
}

fn draw_broken_marker(
    painter: &Painter,
    pane_rect: Rect,
    camera: &Camera,
    aspect: f64,
    src_pos: DVec3,
    missing_target: &str,
    selected: bool,
) {
    let Some(p0) = project_world_px(camera, pane_rect, aspect, src_pos) else {
        return;
    };
    let end = pos2(p0.x + 28.0, p0.y - 22.0);
    if !pane_rect.contains(p0) && !pane_rect.contains(end) {
        return;
    }
    painter.line_segment(
        [p0, end],
        Stroke::new(if selected { 1.8 } else { 1.2 }, COL_BROKEN),
    );
    paint_arrowhead(painter, p0, end, COL_BROKEN, 7.0);
    if selected {
        let lbl = format!("! {missing_target}");
        paint_edge_chip(painter, pos2(end.x + 6.0, end.y - 8.0), &lbl, COL_BROKEN);
    }
}

fn draw_self_loop_badge(
    painter: &Painter,
    pane_rect: Rect,
    camera: &Camera,
    aspect: f64,
    src_pos: DVec3,
    lbl: &str,
    selected: bool,
) {
    if !selected {
        return;
    }
    let Some(pt) = project_world_px(camera, pane_rect, aspect, src_pos) else {
        return;
    };
    if pane_rect.contains(pt) {
        paint_edge_chip(painter, pos2(pt.x, pt.y - 18.0), lbl, COL_VALID);
    }
}

fn paint_edge_chip(painter: &Painter, center: Pos2, text: &str, border: Color32) {
    let font = FontId::monospace(9.5);
    let galley = painter.layout_no_wrap(text.to_owned(), font, Color32::WHITE);
    let pad = vec2(4.0, 2.0);
    let rect = Rect::from_center_size(center, galley.size() + pad * 2.0);
    painter.rect(
        rect,
        CornerRadius::same(3),
        COL_LABEL_BG,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    painter.galley(rect.min + pad, galley, border);
}
