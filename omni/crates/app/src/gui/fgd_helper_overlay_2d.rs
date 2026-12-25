//! 3D FGD helper geometry collection (`sphere`, `light_spot`, `sidelist`, `origin`, `axis`),
//! interactive live radius-handle picking/dragging, and 2D puck + dashed tether overlay painting.

use std::collections::{BTreeMap, BTreeSet};

use egui::{Color32, CornerRadius, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use glam::DVec3;
use omni_session::{Entity, FgdHelper, Map, Session};
use omni_view::{
    Camera, FgdHelperEdge, FgdSphereHandle, append_cubemap_sidelist_edges,
    append_light_spot_cone_edges, append_origin_axis_edges, append_sphere_helper_edges,
    parse_source_angles, source_angle_matrix,
};

use crate::gui::gizmo_overlay_2d_cage::project_world_px;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::effective_hidden_ids;
use crate::gui::studio_43b_state::FgdRadiusDragState;

pub(crate) const MIN_FGD_RADIUS_HU: f64 = 16.0;
pub(crate) const MAX_FGD_RADIUS_HU: f64 = 16_384.0;
const HANDLE_HIT_RADIUS_PX: f32 = 14.0;
const HANDLE_DRAW_RADIUS_PX: f32 = 6.5;
const HU_PER_METER: f64 = 39.3701;

const COL_LIGHT_GOLD: [f32; 4] = [1.0, 0.84, 0.30, 0.90];
const COL_SOUND_CYAN: [f32; 4] = [0.22, 0.88, 0.92, 0.90];
const COL_FADE_LAVENDER: [f32; 4] = [0.76, 0.56, 0.98, 0.85];
const COL_BADGE_BG: Color32 = Color32::from_rgba_premultiplied(0x13, 0x17, 0x20, 0xEC);

/// Collects all 3D FGD helper wireframe edges and interactive radius handles for selected entities.
pub(crate) fn collect_fgd_helper_geometry(
    session: &Session,
    ui_state: &EditorUiState,
) -> (Vec<FgdHelperEdge>, Vec<FgdSphereHandle>) {
    collect_fgd_helper_inner(session, ui_state, true)
}

/// Collects ONLY interactive radius handles without tessellating circles or reconstructing brushes.
pub(crate) fn collect_fgd_sphere_handles(
    session: &Session,
    ui_state: &EditorUiState,
) -> Vec<FgdSphereHandle> {
    collect_fgd_helper_inner(session, ui_state, false).1
}

fn collect_fgd_helper_inner(
    session: &Session,
    ui_state: &EditorUiState,
    emit_edges: bool,
) -> (Vec<FgdHelperEdge>, Vec<FgdSphereHandle>) {
    let mut edges = Vec::new();
    let mut handles = Vec::new();
    let selection = session.selection();
    if selection.is_empty() {
        return (edges, handles);
    }
    let hidden = effective_hidden_ids(session, &ui_state.studio_42b);
    let map = session.map();

    for entity_id in &selection {
        if hidden.contains(entity_id) {
            continue;
        }
        let Some(entity) = map.entities.iter().find(|e| &e.id == entity_id) else {
            continue;
        };
        let Some(fgd_info) = session.fgd_class(&entity.classname) else {
            continue;
        };
        let origin = entity_helper_origin(entity);
        let has_light_cone = fgd_info
            .helpers
            .iter()
            .any(|h| matches!(h, FgdHelper::LightCone));
        let mut emitted_handles: BTreeSet<String> = BTreeSet::new();
        let mut sphere_idx: usize = 0;

        // Pass 1: LightCone first so `light_dynamic`'s shared `distance` handle rides the cone tip.
        if has_light_cone {
            let angles = parse_source_angles(&entity.properties);
            let pitch = parse_prop_f64(&entity.properties, "pitch");
            let inner = parse_prop_f64(&entity.properties, "_inner_cone").unwrap_or(30.0);
            let outer = parse_prop_f64(&entity.properties, "_cone").unwrap_or(45.0);
            let dist_prop = if entity.classname.eq_ignore_ascii_case("light_dynamic") {
                "distance"
            } else {
                "_distance"
            };
            let dist = ui_state
                .studio_43b
                .active_radius_override(&entity.id, dist_prop)
                .or_else(|| positive_prop_f64(&entity.properties, dist_prop))
                .or_else(|| {
                    if dist_prop == "_distance" {
                        positive_prop_f64(&entity.properties, "distance")
                    } else {
                        None
                    }
                })
                .unwrap_or(256.0)
                .clamp(MIN_FGD_RADIUS_HU, MAX_FGD_RADIUS_HU);
            if emit_edges {
                append_light_spot_cone_edges(origin, angles, pitch, inner, outer, dist, &mut edges);
            }
            let qpitch = pitch
                .filter(|v| v.is_finite())
                .map(|p| -p)
                .unwrap_or(angles[0]);
            let fwd =
                (source_angle_matrix(qpitch, angles[1], angles[2]) * DVec3::X).normalize_or_zero();
            let dir = if fwd.length_squared() > 0.5 {
                fwd
            } else {
                DVec3::X
            };
            emitted_handles.insert(dist_prop.to_ascii_lowercase());
            handles.push(FgdSphereHandle {
                entity_id: entity.id.clone(),
                property: dist_prop.to_owned(),
                origin: origin.to_array(),
                radius: dist,
                handle_pos: (origin + dir * dist).to_array(),
                color: COL_LIGHT_GOLD,
            });
        }

        // Pass 2: Remaining FGD helpers (`Sphere`, `SideList`, `Origin`, `Axis`, `Cylinder`).
        for helper in &fgd_info.helpers {
            match helper {
                FgdHelper::LightCone => {}
                FgdHelper::Sphere { property } => {
                    let radius = resolve_sphere_radius(entity, property, ui_state);
                    let Some(radius) = radius else {
                        continue;
                    };
                    let color = sphere_helper_color(&entity.classname, property);
                    if emit_edges {
                        append_sphere_helper_edges(origin, radius, color, &mut edges);
                    }
                    let prop_key = property.to_ascii_lowercase();
                    if emitted_handles.insert(prop_key) {
                        let dir = sphere_handle_dir(property, sphere_idx);
                        handles.push(FgdSphereHandle {
                            entity_id: entity.id.clone(),
                            property: property.clone(),
                            origin: origin.to_array(),
                            radius,
                            handle_pos: (origin + dir * radius).to_array(),
                            color,
                        });
                        sphere_idx += 1;
                    }
                }
                FgdHelper::Cylinder { radius_property } => {
                    if let Some(radius) = resolve_sphere_radius(entity, radius_property, ui_state) {
                        let color = sphere_helper_color(&entity.classname, radius_property);
                        if emit_edges {
                            append_sphere_helper_edges(origin, radius, color, &mut edges);
                        }
                        if emitted_handles.insert(radius_property.to_ascii_lowercase()) {
                            let dir = sphere_handle_dir(radius_property, sphere_idx);
                            handles.push(FgdSphereHandle {
                                entity_id: entity.id.clone(),
                                property: radius_property.clone(),
                                origin: origin.to_array(),
                                radius,
                                handle_pos: (origin + dir * radius).to_array(),
                                color,
                            });
                            sphere_idx += 1;
                        }
                    }
                }
                FgdHelper::SideList { property } if emit_edges => {
                    let target_faces = resolve_sidelist_faces(map, &entity.properties, property);
                    if !target_faces.is_empty() {
                        append_cubemap_sidelist_edges(origin, &target_faces, &mut edges);
                    }
                }
                FgdHelper::Origin { property } if emit_edges => {
                    let pivot = parse_prop_vec3(&entity.properties, property).unwrap_or(origin);
                    append_origin_axis_edges(pivot, None, &mut edges);
                }
                FgdHelper::Axis { property } if emit_edges => {
                    if let Some((a, b)) = parse_axis_endpoints(&entity.properties, property, origin)
                    {
                        append_origin_axis_edges(a, Some(b), &mut edges);
                    }
                }
                FgdHelper::SideList { .. } | FgdHelper::Origin { .. } | FgdHelper::Axis { .. } => {}
            }
        }
    }
    (edges, handles)
}

/// Finds the closest interactive radius handle puck within `14 px` of `norm` (`0..=1`).
pub(crate) fn pick_fgd_radius_handle<'a>(
    camera: &Camera,
    pane_rect: Rect,
    aspect: f64,
    norm: [f64; 2],
    handles: &'a [FgdSphereHandle],
) -> Option<&'a FgdSphereHandle> {
    let cursor = pos2(
        pane_rect.left() + (norm[0] as f32) * pane_rect.width(),
        pane_rect.top() + (norm[1] as f32) * pane_rect.height(),
    );
    let mut best: Option<(&FgdSphereHandle, f32)> = None;
    for handle in handles {
        let pos = DVec3::from_array(handle.handle_pos);
        let Some(px) = project_world_px(camera, pane_rect, aspect, pos) else {
            continue;
        };
        let dist = px.distance(cursor);
        if dist <= HANDLE_HIT_RADIUS_PX && best.is_none_or(|(_, bd)| dist < bd) {
            best = Some((handle, dist));
        }
    }
    best.map(|(h, _)| h)
}

/// Initializes a camera-facing drag plane containing the radial handle vector.
pub(crate) fn begin_fgd_radius_drag(
    handle: &FgdSphereHandle,
    camera: &Camera,
) -> Option<FgdRadiusDragState> {
    let origin = DVec3::from_array(handle.origin);
    let handle_pos = DVec3::from_array(handle.handle_pos);
    let dir = (handle_pos - origin).normalize_or_zero();
    if dir.length_squared() < 0.5 {
        return None;
    }
    let (fwd, _, _) = camera.basis();
    let cam_dir = if camera.kind.is_ortho() {
        fwd.normalize_or_zero()
    } else {
        (handle_pos - camera.position).normalize_or_zero()
    };
    let tangent = dir.cross(cam_dir);
    let plane_normal = if tangent.length_squared() < 1e-4 {
        let fallback = if dir.z.abs() < 0.9 {
            DVec3::Z
        } else {
            DVec3::X
        };
        dir.cross(fallback).cross(dir).normalize_or_zero()
    } else {
        tangent.cross(dir).normalize_or_zero()
    };
    let start_radius = handle.radius.clamp(MIN_FGD_RADIUS_HU, MAX_FGD_RADIUS_HU);
    Some(FgdRadiusDragState {
        entity_id: handle.entity_id.clone(),
        property: handle.property.clone(),
        origin: handle.origin,
        start_radius,
        live_radius: start_radius,
        handle_dir: dir.to_array(),
        color: handle.color,
        drag_plane_normal: plane_normal.to_array(),
    })
}

/// Updates `drag.live_radius` along `drag.handle_dir` (snapped to `grid` unless `ctrl` held).
pub(crate) fn update_fgd_radius_drag(
    drag: &mut FgdRadiusDragState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> bool {
    let origin = DVec3::from_array(drag.origin);
    let dir = DVec3::from_array(drag.handle_dir);
    let plane_n = DVec3::from_array(drag.drag_plane_normal);
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let Some(hit) = Camera::project_ray_to_plane(ray, origin + dir * drag.start_radius, plane_n)
    else {
        return false;
    };
    let raw = (hit - origin).dot(dir);
    if !raw.is_finite() {
        return false;
    }
    let snapped = if !ctrl && grid >= 1.0 {
        (raw / grid).round() * grid
    } else {
        raw
    };
    if !snapped.is_finite() {
        return false;
    }
    let clamped = snapped.clamp(MIN_FGD_RADIUS_HU, MAX_FGD_RADIUS_HU);
    if (clamped - drag.live_radius).abs() > 1e-3 {
        drag.live_radius = clamped;
        true
    } else {
        false
    }
}

/// Paints interactive circular radius handle pucks, radial dashed tethers, and live drag badge.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_fgd_radius_handles_overlay(
    painter: &Painter,
    pane_rect: Rect,
    camera: &Camera,
    aspect: f64,
    handles: &[FgdSphereHandle],
    drag: Option<&FgdRadiusDragState>,
    _lang: Lang,
) {
    if handles.is_empty() || pane_rect.width() < 24.0 || pane_rect.height() < 24.0 {
        return;
    }
    for handle in handles {
        let is_drag = drag.is_some_and(|d| {
            d.entity_id == handle.entity_id && d.property.eq_ignore_ascii_case(&handle.property)
        });
        let p_org = project_world_px(camera, pane_rect, aspect, DVec3::from_array(handle.origin));
        let p_tip = project_world_px(
            camera,
            pane_rect,
            aspect,
            DVec3::from_array(handle.handle_pos),
        );
        let col = f32_rgba_to_color32(handle.color);
        if let (Some(a), Some(b)) = (p_org, p_tip) {
            paint_dashed_line(
                painter,
                a,
                b,
                Stroke::new(if is_drag { 1.6 } else { 1.0 }, col),
            );
        }
        let Some(pt) = p_tip else {
            continue;
        };
        if !pane_rect.contains(pt) {
            continue;
        }
        let r = if is_drag {
            HANDLE_DRAW_RADIUS_PX + 1.5
        } else {
            HANDLE_DRAW_RADIUS_PX
        };
        if is_drag {
            painter.circle_stroke(
                pt,
                r + 3.5,
                Stroke::new(1.5, Color32::from_rgb(0xFF, 0xF0, 0xA8)),
            );
        }
        painter.circle(pt, r, col, Stroke::new(1.4, Color32::BLACK));
        painter.circle_filled(pt, 2.0, Color32::BLACK);

        if is_drag {
            let text = format!(
                "Radius: {:.0} HU ({:.1} m)",
                handle.radius,
                handle.radius / HU_PER_METER
            );
            paint_radius_badge(painter, pos2(pt.x, pt.y - r - 14.0), &text, col);
        }
    }
}

fn paint_dashed_line(painter: &Painter, a: Pos2, b: Pos2, stroke: Stroke) {
    let delta = b - a;
    let len = delta.length();
    if len < 2.0 {
        return;
    }
    let dir = delta / len;
    let mut t = 0.0;
    while t < len {
        let end = (t + 5.0).min(len);
        painter.line_segment([a + dir * t, a + dir * end], stroke);
        t += 10.0;
    }
}

fn paint_radius_badge(painter: &Painter, center: Pos2, text: &str, border: Color32) {
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::monospace(10.0), Color32::WHITE);
    let pad = vec2(6.0, 3.0);
    let rect = Rect::from_center_size(center, galley.size() + pad * 2.0);
    painter.rect(
        rect,
        CornerRadius::same(4),
        COL_BADGE_BG,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    painter.galley(rect.min + pad, galley, Color32::WHITE);
}

fn entity_helper_origin(entity: &Entity) -> DVec3 {
    if let Some(o) = entity.origin() {
        return o;
    }
    let mut sum = DVec3::ZERO;
    let mut count = 0usize;
    for blk in &entity.blocks {
        if let Ok(bb) = blk.bounds() {
            sum += bb.center();
            count += 1;
        }
    }
    if count > 0 {
        sum / (count as f64)
    } else {
        DVec3::ZERO
    }
}

fn resolve_sphere_radius(entity: &Entity, property: &str, ui_state: &EditorUiState) -> Option<f64> {
    if let Some(live) = ui_state
        .studio_43b
        .active_radius_override(&entity.id, property)
    {
        return Some(live.clamp(MIN_FGD_RADIUS_HU, MAX_FGD_RADIUS_HU));
    }
    if let Some(val) = positive_prop_f64(&entity.properties, property) {
        return Some(val);
    }
    let low_cls = entity.classname.to_ascii_lowercase();
    let low_prop = property.to_ascii_lowercase();
    match (low_cls.as_str(), low_prop.as_str()) {
        ("ambient_generic", "radius") => Some(1250.0),
        ("env_soundscape", "radius") => Some(128.0),
        ("light_dynamic", "distance") => Some(256.0),
        _ => None,
    }
}

fn sphere_helper_color(classname: &str, property: &str) -> [f32; 4] {
    let low_prop = property.to_ascii_lowercase();
    let low_cls = classname.to_ascii_lowercase();
    if low_prop.contains("fade") {
        COL_FADE_LAVENDER
    } else if low_cls.contains("ambient") || low_cls.contains("soundscape") {
        COL_SOUND_CYAN
    } else {
        COL_LIGHT_GOLD
    }
}

fn sphere_handle_dir(property: &str, index: usize) -> DVec3 {
    let low = property.to_ascii_lowercase();
    if low == "fademaxdist" || low == "_zero_percent_distance" {
        DVec3::Y
    } else if low == "fademindist" || low == "_fifty_percent_distance" {
        DVec3::X
    } else {
        match index % 3 {
            0 => DVec3::X,
            1 => DVec3::Y,
            _ => DVec3::Z,
        }
    }
}

fn resolve_sidelist_faces(
    map: &Map,
    props: &BTreeMap<String, String>,
    property: &str,
) -> Vec<(DVec3, Vec<DVec3>)> {
    let Some(raw) = prop_ci(props, property) else {
        return Vec::new();
    };
    let ids: BTreeSet<u64> = raw
        .split_whitespace()
        .filter_map(|tok| tok.parse::<u64>().ok())
        .collect();
    if ids.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for block in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        let matched: Vec<usize> = block
            .faces
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.vmf_side_id.filter(|id| ids.contains(id)).map(|_| i))
            .collect();
        if matched.is_empty() {
            continue;
        }
        let Ok(recon) = block.reconstruct() else {
            continue;
        };
        for f_idx in matched {
            if let Some(rf) = recon.faces.iter().find(|r| r.face_index == f_idx) {
                out.push((rf.centroid(), rf.vertices.clone()));
            }
        }
    }
    out
}

fn parse_axis_endpoints(
    props: &BTreeMap<String, String>,
    property: &str,
    fallback_origin: DVec3,
) -> Option<(DVec3, DVec3)> {
    let raw = prop_ci(props, property)?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Some((lhs, rhs)) = raw.split_once(',') {
        let a = parse_vec3_str(lhs)?;
        let b = parse_vec3_str(rhs)?;
        Some((a, b))
    } else {
        let end = parse_vec3_str(raw)?;
        Some((fallback_origin, end))
    }
}

fn prop_ci<'a>(props: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    props
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn parse_prop_f64(props: &BTreeMap<String, String>, key: &str) -> Option<f64> {
    prop_ci(props, key)?
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

fn positive_prop_f64(props: &BTreeMap<String, String>, key: &str) -> Option<f64> {
    parse_prop_f64(props, key).filter(|v| *v > 0.0)
}

fn parse_prop_vec3(props: &BTreeMap<String, String>, key: &str) -> Option<DVec3> {
    parse_vec3_str(prop_ci(props, key)?)
}

fn parse_vec3_str(raw: &str) -> Option<DVec3> {
    let mut it = raw.split_whitespace();
    let x = it.next()?.parse::<f64>().ok()?;
    let y = it.next()?.parse::<f64>().ok()?;
    let z = it.next()?.parse::<f64>().ok()?;
    let v = DVec3::new(x, y, z);
    v.is_finite().then_some(v)
}

fn f32_rgba_to_color32(c: [f32; 4]) -> Color32 {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(to_u8(c[0]), to_u8(c[1]), to_u8(c[2]), to_u8(c[3]))
}
