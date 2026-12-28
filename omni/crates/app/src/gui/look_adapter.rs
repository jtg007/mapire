use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use glam::DVec3;
use omni_session::{
    Aabb, ChalkAuthor, ChalkKind, ChalkMarker, LookCapture, LookProvider, LookRequest, Map,
    Session, TERRAIN_SEAL_NAME, block_has_displacement, is_skybox_ring_block,
    sample_displacement_height_at, skybox_exclusion_aabbs,
};
use omni_view::{
    Camera, ChalkOverlay, ChalkOverlayKind, ContactSheetOptions, DisplayMode, OffscreenRenderer,
    OverlayState, QuadCameras, RealtimeOpticsConfig, RenderOptions, SelectionState, ViewKind,
    displacement_world_bounds, entity_local_bounds, entity_model_lookup_key,
    is_invisible_shell_block, parse_source_angles, rotated_bounds_aabb,
};

use crate::gui::host_models::{
    OffscreenAssets, collect_entity_model_bounds, collect_new_map_assets_for_offscreen,
    resolve_map_skybox_upload,
};

struct LookRendererState {
    offscreen: OffscreenRenderer,
    uploaded_mats: BTreeSet<String>,
    uploaded_models: BTreeSet<String>,
}

/// `omni_session::LookProvider` backed by `omni_view::OffscreenRenderer` + live Empires textures.
pub struct ViewLookProvider {
    renderer: Mutex<Option<LookRendererState>>,
    optics: Mutex<RealtimeOpticsConfig>,
}

impl Default for ViewLookProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewLookProvider {
    /// Creates a lazily initialized offscreen renderer provider (zero GPU cost until first `look`).
    pub fn new() -> Self {
        Self {
            renderer: Mutex::new(None),
            optics: Mutex::new(RealtimeOpticsConfig::default()),
        }
    }

    /// Updates the live Realtime-3D optics config used by subsequent offscreen captures.
    pub fn set_realtime_optics(&self, cfg: RealtimeOpticsConfig) {
        let mut guard = self.optics.lock().unwrap_or_else(|e| e.into_inner());
        *guard = cfg;
    }

    /// Returns the currently configured Realtime-3D optics config.
    pub fn realtime_optics(&self) -> RealtimeOpticsConfig {
        *self.optics.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Converts a session [`ChalkMarker`] into its `omni_view::ChalkOverlay` representation.
pub(crate) fn chalk_marker_to_overlay(marker: &ChalkMarker) -> ChalkOverlay {
    let kind = match marker.kind {
        ChalkKind::Pin => ChalkOverlayKind::Pin,
        ChalkKind::Box => ChalkOverlayKind::Box,
        ChalkKind::Arrow => ChalkOverlayKind::Arrow,
    };
    ChalkOverlay {
        id: marker.id.clone(),
        kind,
        pos: marker.pos,
        end_pos: marker.end_pos,
        label: marker.label.clone(),
        color: marker.color,
        is_agent: marker.author == ChalkAuthor::Agent,
    }
}

impl LookProvider for ViewLookProvider {
    fn capture(
        &self,
        map: &Map,
        hidden: &BTreeSet<String>,
        selection: &BTreeSet<String>,
        leak: &[[f64; 3]],
        req: &LookRequest,
    ) -> Result<LookCapture, String> {
        self.capture_with_chalk(map, hidden, selection, leak, &[], req)
    }

    fn capture_with_chalk(
        &self,
        map: &Map,
        hidden: &BTreeSet<String>,
        selection: &BTreeSet<String>,
        leak: &[[f64; 3]],
        chalk: &[ChalkMarker],
        req: &LookRequest,
    ) -> Result<LookCapture, String> {
        let mut guard = self
            .renderer
            .lock()
            .map_err(|_| "look renderer mutex poisoned".to_owned())?;
        if guard.is_none() {
            let offscreen = OffscreenRenderer::new()
                .map_err(|err| format!("init offscreen renderer: {err}"))?;
            *guard = Some(LookRendererState {
                offscreen,
                uploaded_mats: BTreeSet::new(),
                uploaded_models: BTreeSet::new(),
            });
        }
        let state = guard.as_mut().expect("initialized above");
        // Evict persistent offscreen caches if many distinct maps accumulate across one process.
        if state.uploaded_mats.len() > 256 || state.uploaded_models.len() > 128 {
            state.offscreen.clear_asset_caches();
            state.uploaded_mats.clear();
            state.uploaded_models.clear();
        }
        let OffscreenAssets {
            textures,
            blend_materials,
            models,
            decals,
        } = collect_new_map_assets_for_offscreen(
            map,
            &mut state.uploaded_mats,
            &mut state.uploaded_models,
        );
        let skybox = resolve_map_skybox_upload(map, state.offscreen.renderer().skybox_name());
        let renderer = &mut state.offscreen;
        for blend in &blend_materials {
            renderer.upload_blend_material(blend);
        }
        for (decal, size_hu) in &decals {
            renderer.upload_decal_texture(decal, *size_hu);
        }

        let width = req.width.clamp(64, 4096);
        let height = req.height.clamp(64, 4096);
        let selection_state = build_selection_state(map, hidden, selection);
        let chalk_overlays = if req.show_chalk {
            chalk.iter().map(chalk_marker_to_overlay).collect()
        } else {
            Vec::new()
        };
        let overlays = OverlayState {
            show_grid: true,
            grid_size: 64.0,
            leak_polyline: leak.to_vec(),
            chalk_overlays,
            ..OverlayState::default()
        };
        let opts = RenderOptions {
            width,
            height,
            display_mode: DisplayMode::Textured,
            selection: selection_state,
            overlays,
            textures,
            models,
            skybox,
            realtime_optics: self.realtime_optics(),
            ..RenderOptions::default()
        };

        let bounds = compute_map_bounds(map);
        let view_lower = req.view.trim().to_ascii_lowercase();
        let png_bytes = if matches!(view_lower.as_str(), "contact_sheet" | "qa" | "visual_qa") {
            let focus_at = req
                .at
                .or_else(|| chalk.first().map(|c| c.pos))
                .or_else(|| leak.first().copied())
                .or_else(|| default_contact_focus(map, &bounds));
            let eye_from = req
                .from
                .or_else(|| default_contact_eye(map, &bounds, focus_at));
            let sheet = ContactSheetOptions {
                width,
                height,
                focus_at,
                eye_from,
                bounds,
            };
            renderer
                .render_contact_sheet_png(map, &sheet, &opts)
                .map_err(|err| format!("render contact sheet png: {err}"))?
        } else if view_lower == "quad" {
            let mut quad = QuadCameras::default();
            quad.frame_all(&bounds);
            renderer
                .render_quad_png(map, &quad, &opts)
                .map_err(|err| format!("render quad png: {err}"))?
        } else {
            let kind = parse_view_kind(&view_lower);
            let mut cam = Camera::default_for(kind);
            cam.frame_bounds(&bounds);
            if let (Some(from), Some(at)) = (req.from, req.at) {
                cam.look_at(DVec3::from_array(from), DVec3::from_array(at));
            } else if let Some(from) = req.from {
                cam.look_at(DVec3::from_array(from), bounds.center());
            } else if let Some(at) = req.at {
                cam.look_at(cam.position, DVec3::from_array(at));
            }
            renderer
                .render_map_png(map, &cam, &opts)
                .map_err(|err| format!("render map png: {err}"))?
        };

        let png_base64 = if let Some(out_path) = &req.out_path {
            let path = Path::new(out_path);
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|err| format!("create output dir `{}`: {err}", parent.display()))?;
            }
            fs::write(path, &png_bytes)
                .map_err(|err| format!("write PNG `{}`: {err}", path.display()))?;
            None
        } else {
            Some(encode_base64(&png_bytes))
        };

        let summary = format!(
            "Rendered {width}x{height} `{view_lower}` view ({} blocks, {} entities, {} PNG bytes)",
            map.blocks.len(),
            map.entities.len(),
            png_bytes.len()
        );
        Ok(LookCapture {
            width,
            height,
            out_path: req.out_path.clone(),
            bytes_len: png_bytes.len(),
            png_base64,
            summary,
        })
    }
}

/// Convenience helper for CLI `--headless-screenshot <out.png>`.
pub fn capture_map_png_to_file(
    session: &Session,
    out_path: &Path,
    view: &str,
) -> Result<LookCapture, String> {
    let provider = ViewLookProvider::new();
    let leak: Vec<[f64; 3]> = session
        .last_leak()
        .map(|l| l.points.clone())
        .unwrap_or_default();
    let req = LookRequest {
        view: view.to_owned(),
        width: 1280,
        height: 720,
        out_path: Some(out_path.to_string_lossy().into_owned()),
        ..LookRequest::default()
    };
    provider.capture(
        session.map(),
        session.hidden_ids(),
        session.selection_set(),
        &leak,
        &req,
    )
}

pub(crate) fn build_selection_state(
    map: &Map,
    hidden: &BTreeSet<String>,
    selection: &BTreeSet<String>,
) -> SelectionState {
    let mut state = SelectionState {
        hidden_ids: hidden.clone(),
        ..SelectionState::default()
    };
    for id in selection {
        if map.blocks.iter().any(|b| &b.id == id) {
            state.selected_blocks.insert(id.clone());
        } else if map.entities.iter().any(|e| &e.id == id) {
            state.selected_entities.insert(id.clone());
        }
    }
    state
}

fn is_atmosphere_helper_entity(classname: &str) -> bool {
    matches!(
        classname.to_ascii_lowercase().as_str(),
        "light_environment"
            | "env_fog_controller"
            | "emp_info_params"
            | "emp_info_map_overview"
            | "env_sun"
            | "sky_camera"
    )
}

/// Computes playable interior bounds for camera framing, excluding invisible shell walls,
/// buried `terrain_seal` slabs, detached 3D skybox compartments (both Mapire-tagged and external
/// Hammer VMFs), corrupt out-of-world outlier coordinates, and high-altitude atmosphere helpers.
pub fn compute_map_bounds(map: &Map) -> Aabb {
    const MAX_PLAYABLE_COORD_HU: f64 = 33_000.0;
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    let model_bounds = collect_entity_model_bounds(map);
    let sky_boxes = skybox_exclusion_aabbs(map);
    let sky_cam_pos = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
        .and_then(|e| e.origin())
        .filter(|p| p.is_finite());
    let in_3d_skybox = |pt: DVec3| -> bool {
        if sky_boxes.iter().any(|(lo, hi)| {
            pt.x >= lo[0] - 64.0
                && pt.x <= hi[0] + 64.0
                && pt.y >= lo[1] - 64.0
                && pt.y <= hi[1] + 64.0
                && pt.z >= lo[2] - 64.0
                && pt.z <= hi[2] + 64.0
        }) {
            return true;
        }
        if let Some(sc) = sky_cam_pos {
            let detached = sc.z < -1024.0 || sc.length() > 2048.0;
            if detached && pt.distance(sc) < 1536.0 {
                return true;
            }
        }
        false
    };
    let in_world_range =
        |pt: DVec3| pt.is_finite() && pt.abs().max_element() <= MAX_PLAYABLE_COORD_HU;

    for block in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        if is_invisible_shell_block(block)
            || is_skybox_ring_block(block)
            || block.name.as_deref() == Some(TERRAIN_SEAL_NAME)
        {
            continue;
        }
        if let Some(b) = displacement_world_bounds(block).or_else(|| block.bounds().ok()) {
            let c = b.center();
            if in_3d_skybox(c) || !in_world_range(b.min) || !in_world_range(b.max) {
                continue;
            }
            min = min.min(b.min);
            max = max.max(b.max);
            any = true;
        }
    }
    for ent in &map.entities {
        if is_atmosphere_helper_entity(&ent.classname) {
            continue;
        }
        if let Some(o) = ent.origin() {
            if !in_world_range(o) || in_3d_skybox(o) {
                continue;
            }
            let key = entity_model_lookup_key(ent);
            let (lmin, lmax) = model_bounds
                .get(&key)
                .map(|&(a, b)| {
                    (
                        DVec3::from_array(a.map(f64::from)),
                        DVec3::from_array(b.map(f64::from)),
                    )
                })
                .unwrap_or_else(|| entity_local_bounds(&ent.classname));
            let wbb = rotated_bounds_aabb(o, lmin, lmax, parse_source_angles(&ent.properties));
            min = min.min(wbb.min);
            max = max.max(wbb.max);
            any = true;
        }
    }

    // Fallback when a map contains only skybox shells or atmosphere helpers.
    if !any {
        for block in &map.blocks {
            if let Ok(b) = block.bounds() {
                min = min.min(b.min);
                max = max.max(b.max);
                any = true;
            }
        }
    }

    if any && min.is_finite() && max.is_finite() {
        Aabb { min, max }
    } else {
        Aabb {
            min: DVec3::ZERO,
            max: DVec3::new(384.0, 256.0, 160.0),
        }
    }
}

/// Computes a comfortable initial 3D editor camera `(eye, target)` for large maps
/// (`horizontal extent > 3500 HU`) so opening an outdoor map starts close to the playable center
/// instead of tens of thousands of HU away in outer space. Returns `None` for compact rooms/maps
/// where `Camera::frame_bounds` is already close-up.
pub fn large_map_editor_start_pose(map: &Map, bounds: &Aabb) -> Option<(DVec3, DVec3)> {
    const LARGE_MAP_THRESHOLD_HU: f64 = 3_500.0;
    let size = bounds.size();
    let horiz = size.x.max(size.y);
    if !horiz.is_finite() || horiz <= LARGE_MAP_THRESHOLD_HU {
        return None;
    }
    let c = bounds.center();
    let playable_disps = playable_disp_ids(map);
    let center_ground_z = if playable_disps.is_empty() {
        None
    } else {
        sample_displacement_height_at(&map.blocks, c.x, c.y, Some(&playable_disps))
    }
    .unwrap_or_else(|| bounds.min.z + (size.z * 0.25).min(256.0));
    let target = DVec3::new(c.x, c.y, center_ground_z + 128.0);
    let dist = (horiz * 0.16).clamp(1_600.0, 3_600.0);
    let yaw_sc = glam::DVec2::from_angle(40.0_f64.to_radians());
    let pitch_sc = glam::DVec2::from_angle((-24.0_f64).to_radians());
    let dir = DVec3::new(yaw_sc.x * pitch_sc.x, yaw_sc.y * pitch_sc.x, pitch_sc.y).normalize();
    let mut eye = target - dir * dist;
    if !playable_disps.is_empty()
        && let Some(eye_gz) =
            sample_displacement_height_at(&map.blocks, eye.x, eye.y, Some(&playable_disps))
    {
        eye.z = eye.z.max(eye_gz + 384.0);
    }
    Some((eye, target))
}

/// Picks an initial RMB fly speed scaled to map extent (`640 HU/s` for compact rooms up to
/// `3072 HU/s` for large outdoor maps, rounded to clean `64 HU/s` steps).
pub fn recommended_fly_speed_for_bounds(bounds: &Aabb) -> f64 {
    let span = bounds.size().x.max(bounds.size().y);
    let base = crate::gui::studio_43a_state::DEFAULT_FLY_SPEED_HU_S;
    if !span.is_finite() || span <= 2_048.0 {
        base
    } else {
        (((span * 0.12) / 64.0).round() * 64.0).clamp(base, 3_072.0)
    }
}

/// Shortest Euclidean distance from `point` to the surface of `bounds` (`0.0` when inside).
pub fn distance_to_aabb(point: DVec3, bounds: &Aabb) -> f64 {
    if !point.is_finite() || !bounds.min.is_finite() || !bounds.max.is_finite() {
        return 0.0;
    }
    let lo = bounds.min.min(bounds.max);
    let hi = bounds.min.max(bounds.max);
    point.distance(point.clamp(lo, hi))
}

fn default_contact_focus(map: &Map, bounds: &Aabb) -> Option<[f64; 3]> {
    let c = bounds.center();
    let playable_disps = playable_disp_ids(map);
    if playable_disps.is_empty() {
        return None;
    }
    let gz = sample_displacement_height_at(&map.blocks, c.x, c.y, Some(&playable_disps))?;
    Some([c.x, c.y, gz + 64.0])
}

fn default_contact_eye(map: &Map, bounds: &Aabb, focus_at: Option<[f64; 3]>) -> Option<[f64; 3]> {
    let playable_disps = playable_disp_ids(map);
    if playable_disps.is_empty() {
        return None;
    }
    let focus = focus_at
        .map(DVec3::from_array)
        .unwrap_or_else(|| bounds.center());
    let sz = bounds.size();
    let off = (sz.x.max(sz.y) * 0.22).clamp(160.0, 512.0);
    let raw = focus + DVec3::new(-off * 0.85, -off * 0.55, 160.0);
    let ground_z = sample_displacement_height_at(&map.blocks, raw.x, raw.y, Some(&playable_disps))
        .unwrap_or(focus.z);
    Some([raw.x, raw.y, raw.z.max(ground_z + 128.0)])
}

fn playable_disp_ids(map: &Map) -> BTreeSet<String> {
    map.blocks
        .iter()
        .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
        .map(|b| b.id.clone())
        .collect()
}

fn parse_view_kind(name: &str) -> ViewKind {
    match name {
        "top" | "top_xy" => ViewKind::TopXY,
        "front" | "front_xz" => ViewKind::FrontXZ,
        "side" | "side_yz" => ViewKind::SideYZ,
        _ => ViewKind::Perspective3D,
    }
}

/// Pure-Rust RFC 4648 standard Base64 encoder for inline MCP `ContentBlock::image` PNG delivery.
pub(crate) fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}
