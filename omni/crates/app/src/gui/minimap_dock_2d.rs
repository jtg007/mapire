//! Optional non-modal 2D topography minimap dock (`Paket 6.2` + `Paket 6.3a` live sector grid).
//! Uses square `MinimapOverview` framing, excludes detached 3D-skybox geometry, caches
//! `overview` + `cfg_hash` so zero union-find runs per frame, and renders VTF-matched annotations.

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Frame, Layout, Margin, Pos2, Rect, RichText,
    Role, Sense, Stroke, StrokeKind, WidgetInfo, pos2, vec2,
};
use omni_session::{
    Block, Map, MapReleaseConfig, MinimapAnnotation, MinimapOverview, Session, SymmetryMode,
    classify_block_zone_kind, classify_entity_zone_kind, compute_minimap_overview_for_config,
    is_water_material, map_zone_spec, sample_displacement_height_and_normal_at,
    sector_code_at_world, sector_grid_dims, skybox_exclusion_aabbs,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::mini_btn;
use crate::gui::minimap_editor_canvas::{framing_hash, label_rgb, stroke_rgb, zone_colors};
use crate::gui::state::EditorUiState;
use crate::gui::studio_62_state::{MinimapRasterCache, UiAction62};
use crate::gui::theme;

const DOCK_SIZE: (f32, f32) = (260.0, 296.0);
const MAP_CANVAS_PX: f32 = 236.0;
const GRID_DIM: usize = 40;

fn is_all_skybox(blk: &Block) -> bool {
    !blk.faces.is_empty()
        && blk
            .faces
            .iter()
            .all(|f| f.material.to_ascii_lowercase().contains("toolsskybox"))
}

/// Builds a cached `40x40` square top-down minimap snapshot matching `MinimapOverview` bounds.
pub fn build_minimap_cache(map: &Map, rev: u64, cfg: &MapReleaseConfig) -> MinimapRasterCache {
    let overview = compute_minimap_overview_for_config(map, cfg);
    let cfg_hash = framing_hash(&cfg.briefing);
    let min_x = overview.min_bounds_x;
    let max_x = overview.max_bounds_x;
    let min_y = overview.max_bounds_y; // south (min world Y)
    let max_y = overview.min_bounds_y; // north (max world Y)

    let mut footprints = Vec::new();
    let mut zones = Vec::new();
    let mut water_bounds = Vec::new();
    let mut solid_blocks: Vec<([f64; 3], [f64; 3])> = Vec::new();
    let mut be_points = Vec::new();
    let mut nf_points = Vec::new();
    let mut res_points = Vec::new();

    let sky_aabbs = skybox_exclusion_aabbs(map);
    let in_skybox = |p: [f64; 3]| -> bool {
        sky_aabbs.iter().any(|&(lo, hi)| {
            p[0] >= lo[0]
                && p[0] <= hi[0]
                && p[1] >= lo[1]
                && p[1] <= hi[1]
                && p[2] >= lo[2]
                && p[2] <= hi[2]
        })
    };

    let mut ingest_block = |blk: &Block, force_zone: Option<[f32; 4]>| {
        if is_all_skybox(blk) {
            return;
        }
        let Ok(bb) = blk.bounds() else {
            return;
        };
        let ctr = [
            (bb.min.x + bb.max.x) * 0.5,
            (bb.min.y + bb.max.y) * 0.5,
            (bb.min.z + bb.max.z) * 0.5,
        ];
        if in_skybox(ctr) {
            return;
        }
        if let Some(rgba) = force_zone {
            zones.push(([bb.min.x, bb.min.y], [bb.max.x, bb.max.y], rgba));
        } else if let Some(zk) = classify_block_zone_kind(blk) {
            zones.push((
                [bb.min.x, bb.min.y],
                [bb.max.x, bb.max.y],
                map_zone_spec(zk).color_rgba,
            ));
        } else if blk
            .faces
            .iter()
            .any(|f| is_water_material(&f.material.to_ascii_lowercase()))
        {
            water_bounds.push((bb.min.x, bb.min.y, bb.max.x, bb.max.y, bb.max.z));
        } else if !blk.faces.iter().any(|f| f.displacement.is_some()) {
            footprints.push(([bb.min.x, bb.min.y], [bb.max.x, bb.max.y]));
            solid_blocks.push((
                [bb.min.x, bb.min.y, bb.min.z],
                [bb.max.x, bb.max.y, bb.max.z],
            ));
        }
    };

    for blk in &map.blocks {
        ingest_block(blk, None);
    }
    for ent in &map.entities {
        let cls = ent.classname.trim().to_ascii_lowercase();
        let ez = classify_entity_zone_kind(ent).map(|zk| map_zone_spec(zk).color_rgba);
        for b in &ent.blocks {
            ingest_block(b, ez);
        }
        if let Some(o) = ent.origin()
            && !in_skybox([o.x, o.y, o.z])
        {
            if cls == "emp_imp_commander" || cls == "emp_info_player_imp" {
                be_points.push([o.x, o.y]);
            } else if cls == "emp_nf_commander" || cls == "emp_info_player_nf" {
                nf_points.push([o.x, o.y]);
            } else if cls == "emp_resource_point" {
                res_points.push([o.x, o.y]);
            }
        }
    }

    let step_x = (max_x - min_x).max(1.0) / GRID_DIM as f64;
    let step_y = (max_y - min_y).max(1.0) / GRID_DIM as f64;
    let mut raw_z = vec![None; GRID_DIM * GRID_DIM];
    let mut water_mask = vec![false; GRID_DIM * GRID_DIM];
    let (mut z_lo, mut z_hi) = (f64::INFINITY, f64::NEG_INFINITY);

    for iy in 0..GRID_DIM {
        let wy = min_y + (iy as f64 + 0.5) * step_y;
        for ix in 0..GRID_DIM {
            let wx = min_x + (ix as f64 + 0.5) * step_x;
            let idx = iy * GRID_DIM + ix;
            let mut best_z =
                sample_displacement_height_and_normal_at(&map.blocks, wx, wy, None).map(|(z, _)| z);
            if best_z.is_none() {
                for &(lo, hi) in &solid_blocks {
                    if wx >= lo[0] && wx <= hi[0] && wy >= lo[1] && wy <= hi[1] {
                        best_z = Some(best_z.map_or(hi[2], |cur| cur.max(hi[2])));
                    }
                }
            }
            if let Some(z) = best_z {
                z_lo = z_lo.min(z);
                z_hi = z_hi.max(z);
                raw_z[idx] = Some(z);
                water_mask[idx] = water_bounds.iter().any(|&(lx, ly, hx, hy, wz)| {
                    wx >= lx && wx <= hx && wy >= ly && wy <= hy && wz >= z - 4.0
                });
            }
        }
    }

    let z_span = (z_hi - z_lo).max(1.0);
    let elev_norm = raw_z
        .into_iter()
        .map(|oz| oz.map(|z| ((z - z_lo) / z_span).clamp(0.0, 1.0) as f32))
        .collect();

    MinimapRasterCache {
        rev,
        cfg_hash,
        overview,
        lo_xy: [min_x, min_y],
        hi_xy: [max_x, max_y],
        grid_dim: GRID_DIM,
        elev_norm,
        water_mask,
        footprints,
        zones,
        be_points,
        nf_points,
        res_points,
    }
}

/// Renders the optional bottom-right non-modal 2D topography minimap dock when open.
pub fn draw_minimap_dock_2d(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    if !state.studio_42b.tactics_62.minimap_open {
        return;
    }
    let de = state.lang == Lang::De;
    let cfg = session.resolved_release_config();
    let fhash = framing_hash(&cfg.briefing);
    let rev = session.revision();
    let st = &mut state.studio_42b.tactics_62;
    if st
        .cached_minimap
        .as_ref()
        .is_none_or(|c| c.rev != rev || c.cfg_hash != fhash)
    {
        st.cached_minimap = Some(build_minimap_cache(session.map(), rev, &cfg));
    }
    let Some(cache_ov) = st.cached_minimap.as_ref().map(|c| c.overview.clone()) else {
        return;
    };
    let cam_sector = sector_code_at_world(&cache_ov, st.camera_pos_xy[0], st.camera_pos_xy[1]);

    let w = DOCK_SIZE.0.min((panel_rect.width() - 24.0).max(200.0));
    let h = DOCK_SIZE.1.min((panel_rect.height() - 24.0).max(200.0));
    let x = (panel_rect.right() - w - 12.0).max(panel_rect.left() + 12.0);
    let y = (panel_rect.bottom() - h - 12.0).max(panel_rect.top() + 48.0);
    egui::Area::new(egui::Id::unique("omni_minimap_dock_2d"))
        .fixed_pos(pos2(x, y))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::SURFACE_CARD)
                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                .corner_radius(theme::RADIUS_MD)
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_width((w - 20.0).max(160.0));
                    ui.spacing_mut().item_spacing.y = 6.0;
                    ui.horizontal(|ui| {
                        let base = if de { "2D-Minimap" } else { "2D Minimap" };
                        ui.label(
                            RichText::new(format!("{base} [{cam_sector}]"))
                                .size(12.0)
                                .color(theme::TEXT_TITLE)
                                .strong(),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let c_lbl = if de {
                                "Minimap schließen"
                            } else {
                                "Close Minimap"
                            };
                            if mini_btn(ui, "X", c_lbl, vec2(22.0, 20.0)).clicked() {
                                st.minimap_open = false;
                                actions.push(UiAction::Action62(UiAction62::OverlayChanged));
                            }
                        });
                    });
                    let side = MAP_CANVAS_PX.min(ui.available_width()).max(140.0);
                    let (rect, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click());
                    let a_lbl = if de {
                        "2D-Minimap (Klick teleportiert Kamera)"
                    } else {
                        "2D Minimap (click teleports camera)"
                    };
                    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, a_lbl));
                    let p = ui.painter_at(rect);
                    p.rect_filled(
                        rect,
                        CornerRadius::same(3),
                        Color32::from_rgb(0x10, 0x13, 0x18),
                    );
                    if let Some(cache) = st.cached_minimap.as_ref() {
                        paint_minimap_contents(
                            &p,
                            rect,
                            cache,
                            st,
                            &cfg.briefing.editor.annotations,
                            st.camera_pos_xy,
                            state.camera_basis.0,
                        );
                        if resp.clicked()
                            && let Some(pos) = resp.interact_pointer_pos()
                        {
                            let u = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) as f64;
                            let v =
                                (1.0 - (pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) as f64;
                            let wx = cache.lo_xy[0] + u * (cache.hi_xy[0] - cache.lo_xy[0]);
                            let wy = cache.lo_xy[1] + v * (cache.hi_xy[1] - cache.lo_xy[1]);
                            actions
                                .push(UiAction::Action62(UiAction62::TeleportCameraXy([wx, wy])));
                        }
                    }
                    p.rect_stroke(
                        rect,
                        CornerRadius::same(3),
                        Stroke::new(1.0, theme::BORDER),
                        StrokeKind::Inside,
                    );
                    let hint = if de {
                        "Klick: Kamera springt zur Position"
                    } else {
                        "Click: jump camera to position"
                    };
                    ui.label(RichText::new(hint).size(9.5).color(theme::TEXT_SUBTLE));
                });
        });
}

#[allow(clippy::too_many_arguments)]
fn paint_minimap_contents(
    p: &egui::Painter,
    rect: Rect,
    cache: &MinimapRasterCache,
    st: &crate::gui::studio_62_state::Studio62State,
    annotations: &[MinimapAnnotation],
    cam_pos_xy: [f64; 2],
    cam_fwd: glam::DVec3,
) {
    let dim = cache.grid_dim;
    let cw = rect.width() / dim as f32;
    let ch = rect.height() / dim as f32;
    let span_x = (cache.hi_xy[0] - cache.lo_xy[0]).max(1.0);
    let span_y = (cache.hi_xy[1] - cache.lo_xy[1]).max(1.0);
    let to_px = |wx: f64, wy: f64| -> Pos2 {
        let fx = ((wx - cache.lo_xy[0]) / span_x) as f32;
        let fy = 1.0 - ((wy - cache.lo_xy[1]) / span_y) as f32;
        pos2(
            rect.left() + fx * rect.width(),
            rect.top() + fy * rect.height(),
        )
    };

    for iy in 0..dim {
        for ix in 0..dim {
            let idx = iy * dim + ix;
            let Some(e) = cache.elev_norm[idx] else {
                continue;
            };
            let col = if cache.water_mask[idx] {
                Color32::from_rgb(0x28, 0x5c, 0x8a)
            } else {
                let l = 34 + (e * 96.0) as u8;
                Color32::from_rgb(l, l + 10, l + 4)
            };
            let rx = rect.left() + ix as f32 * cw;
            let ry = rect.bottom() - (iy + 1) as f32 * ch;
            p.rect_filled(
                Rect::from_min_size(pos2(rx, ry), vec2(cw + 0.5, ch + 0.5)),
                CornerRadius::ZERO,
                col,
            );
        }
    }

    let fp_col = Color32::from_rgba_unmultiplied(0xc8, 0xd0, 0xdc, 130);
    for &(lo, hi) in &cache.footprints {
        p.rect_filled(
            Rect::from_two_pos(to_px(lo[0], lo[1]), to_px(hi[0], hi[1])),
            CornerRadius::ZERO,
            fp_col,
        );
    }
    for &(lo, hi, rgba) in &cache.zones {
        let c = Color32::from_rgba_unmultiplied(
            (rgba[0] * 255.0) as u8,
            (rgba[1] * 255.0) as u8,
            (rgba[2] * 255.0) as u8,
            120,
        );
        p.rect_filled(
            Rect::from_two_pos(to_px(lo[0], lo[1]), to_px(hi[0], hi[1])),
            CornerRadius::ZERO,
            c,
        );
    }

    if st.show_sym_axis {
        let c = to_px(0.0, 0.0);
        let sc = Stroke::new(1.0, Color32::from_rgb(0x29, 0xe0, 0xfa));
        if matches!(st.sym_mode, SymmetryMode::MirrorX | SymmetryMode::QuadXY) {
            p.line_segment([pos2(c.x, rect.top()), pos2(c.x, rect.bottom())], sc);
        }
        if matches!(st.sym_mode, SymmetryMode::MirrorY | SymmetryMode::QuadXY) {
            p.line_segment([pos2(rect.left(), c.y), pos2(rect.right(), c.y)], sc);
        }
        if st.sym_mode == SymmetryMode::Point180 {
            p.circle_stroke(c, 5.0, sc);
        }
    }
    if st.show_artillery_rings
        && let Some((_, arty)) = st.cached_arty.as_ref()
    {
        let ac = Stroke::new(1.0, Color32::from_rgb(0xf6, 0x9e, 0x3b));
        for ring in &arty.rings {
            let pts: Vec<Pos2> = ring
                .rim_points
                .iter()
                .map(|pt| to_px(pt[0], pt[1]))
                .collect();
            if pts.len() >= 3 {
                p.add(egui::Shape::closed_line(pts, ac));
            }
        }
    }
    if st.show_sightlines
        && let Some(sight) = st.cached_sight.as_ref()
    {
        let sc = Stroke::new(1.0, Color32::from_rgb(0x6e, 0xe7, 0x9b));
        for seg in sight.longest_sightlines.iter().take(4) {
            p.line_segment(
                [to_px(seg.from[0], seg.from[1]), to_px(seg.to[0], seg.to[1])],
                sc,
            );
        }
    }

    paint_dock_annotations(p, annotations, &to_px);
    for pt in &cache.res_points {
        p.circle_filled(
            to_px(pt[0], pt[1]),
            2.8,
            Color32::from_rgb(0xe8, 0xc8, 0x45),
        );
    }
    for pt in &cache.be_points {
        p.circle_filled(
            to_px(pt[0], pt[1]),
            3.5,
            Color32::from_rgb(0x3a, 0x8b, 0xf6),
        );
    }
    for pt in &cache.nf_points {
        p.circle_filled(
            to_px(pt[0], pt[1]),
            3.5,
            Color32::from_rgb(0xe8, 0x5c, 0x3a),
        );
    }
    paint_sector_grid_and_labels(p, rect, &cache.overview, &to_px);
    paint_dock_label_pills(p, rect, annotations, &to_px);

    let raw_c = to_px(cam_pos_xy[0], cam_pos_xy[1]);
    let cc = pos2(
        raw_c.x.clamp(rect.left() + 4.0, rect.right() - 4.0),
        raw_c.y.clamp(rect.top() + 4.0, rect.bottom() - 4.0),
    );
    let f2 = egui::vec2(cam_fwd.x as f32, -(cam_fwd.y as f32));
    let len = f2.length();
    if len > 1e-4 {
        let dir = f2 / len;
        let perp = egui::vec2(-dir.y, dir.x);
        p.add(egui::Shape::convex_polygon(
            vec![
                cc,
                cc + dir * 16.0 - perp * 8.0,
                cc + dir * 16.0 + perp * 8.0,
            ],
            Color32::from_rgba_unmultiplied(0xff, 0xff, 0xff, 44),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xff, 0xff, 0xff, 160)),
        ));
    }
}

fn paint_dock_annotations(
    p: &egui::Painter,
    annotations: &[MinimapAnnotation],
    to_px: &impl Fn(f64, f64) -> Pos2,
) {
    for ann in annotations {
        if let MinimapAnnotation::ZoneRect {
            kind,
            min_xy,
            max_xy,
        } = ann
        {
            let (fill, border) = zone_colors(*kind);
            let r = Rect::from_two_pos(to_px(min_xy[0], min_xy[1]), to_px(max_xy[0], max_xy[1]));
            p.rect(
                r,
                CornerRadius::ZERO,
                fill,
                Stroke::new(1.0, border),
                StrokeKind::Inside,
            );
        }
    }
    for ann in annotations {
        if let MinimapAnnotation::Polyline {
            kind, points_xy, ..
        } = ann
            && points_xy.len() >= 2
        {
            let (casing, col) = stroke_rgb(*kind);
            let pts: Vec<Pos2> = points_xy.iter().map(|pt| to_px(pt[0], pt[1])).collect();
            p.add(egui::Shape::line(pts.clone(), Stroke::new(2.8, casing)));
            p.add(egui::Shape::line(pts, Stroke::new(1.6, col)));
        }
    }
}

fn paint_dock_label_pills(
    p: &egui::Painter,
    rect: Rect,
    annotations: &[MinimapAnnotation],
    to_px: &impl Fn(f64, f64) -> Pos2,
) {
    let font = FontId::monospace(8.0);
    for ann in annotations {
        if let MinimapAnnotation::Label {
            pos_xy,
            text,
            color,
            ..
        } = ann
        {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let c = to_px(pos_xy[0], pos_xy[1]);
            if !rect.contains(c) {
                continue;
            }
            let fg = label_rgb(*color);
            let w = (trimmed.chars().count() as f32 * 5.2 + 6.0).max(16.0);
            let pill = Rect::from_center_size(c, vec2(w, 12.0));
            p.rect(
                pill,
                CornerRadius::same(2),
                Color32::from_rgba_unmultiplied(10, 14, 20, 205),
                Stroke::new(0.8, fg),
                StrokeKind::Inside,
            );
            p.text(c, Align2::CENTER_CENTER, trimmed, font.clone(), fg);
        }
    }
}

fn paint_sector_grid_and_labels(
    p: &egui::Painter,
    rect: Rect,
    overview: &MinimapOverview,
    to_px: &impl Fn(f64, f64) -> Pos2,
) {
    let (cols, rows) = sector_grid_dims(overview);
    let sw = overview.sector_width.clamp(64, 1024) as f64 / 1024.0;
    let sh = overview.sector_height.clamp(64, 1024) as f64 / 1024.0;
    let cell_w_hu = (overview.max_bounds_x - overview.min_bounds_x).max(1.0) * sw;
    let cell_h_hu = (overview.min_bounds_y - overview.max_bounds_y).max(1.0) * sh;
    let line_shadow = Stroke::new(1.5, Color32::from_rgba_unmultiplied(0x08, 0x0a, 0x0e, 110));
    let line_fg = Stroke::new(0.8, Color32::from_rgba_unmultiplied(0xdc, 0xe6, 0xf2, 82));
    for c in 1..cols {
        let px = to_px(overview.min_bounds_x + c as f64 * cell_w_hu, 0.0).x;
        if px > rect.left() + 1.0 && px < rect.right() - 1.0 {
            p.line_segment([pos2(px, rect.top()), pos2(px, rect.bottom())], line_shadow);
            p.line_segment([pos2(px, rect.top()), pos2(px, rect.bottom())], line_fg);
        }
    }
    for r in 1..rows {
        let py = to_px(0.0, overview.min_bounds_y - r as f64 * cell_h_hu).y;
        if py > rect.top() + 1.0 && py < rect.bottom() - 1.0 {
            p.line_segment([pos2(rect.left(), py), pos2(rect.right(), py)], line_shadow);
            p.line_segment([pos2(rect.left(), py), pos2(rect.right(), py)], line_fg);
        }
    }
    let font = FontId::monospace(8.5);
    let lbl_fg = Color32::from_rgba_unmultiplied(0xe6, 0xee, 0xf8, 185);
    let lbl_bg = Color32::from_rgba_unmultiplied(0x06, 0x08, 0x0c, 200);
    for r in 0..rows {
        let wy0 = overview.min_bounds_y - r as f64 * cell_h_hu;
        let wy1 = (wy0 - cell_h_hu).max(overview.max_bounds_y);
        for c in 0..cols {
            let wx0 = overview.min_bounds_x + c as f64 * cell_w_hu;
            let wx1 = (wx0 + cell_w_hu).min(overview.max_bounds_x);
            let cell_r = Rect::from_two_pos(to_px(wx0, wy0), to_px(wx1, wy1)).intersect(rect);
            if cell_r.width() < 20.0 || cell_r.height() < 14.0 {
                continue;
            }
            let code = format!("{}{}", sector_col_letter(c), rows - r);
            let tp = pos2(cell_r.left() + 3.0, cell_r.top() + 2.0);
            p.text(
                tp + vec2(1.0, 1.0),
                Align2::LEFT_TOP,
                &code,
                font.clone(),
                lbl_bg,
            );
            p.text(tp, Align2::LEFT_TOP, &code, font.clone(), lbl_fg);
        }
    }
}

fn sector_col_letter(mut col: usize) -> String {
    let mut chars = Vec::new();
    loop {
        chars.push((b'A' + (col % 26) as u8) as char);
        if col < 26 {
            break;
        }
        col = col / 26 - 1;
    }
    chars.into_iter().rev().collect()
}
