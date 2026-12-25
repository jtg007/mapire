//! Paket 4.3b action dispatch, non-blocking [`AssetStreamer`] integration, FGD helper overlay
//! sync, and `GestureGate`-protected live radius-handle dragging on [`StudioHost`].

use std::collections::BTreeMap;
use std::sync::Arc;

use omni_session::{AssetStreamEvent, Command, Map, Session, global_asset_catalog};
use omni_view::{
    OverlayState, SkyboxUpload, TextureUpload, ViewKind, ViewRenderer, canonical_material_key,
    entity_model_lookup_key, entity_skin, is_non_solid_tool_material, overlay_material,
};

use crate::gui::chrome::UiAction;
use crate::gui::fgd_helper_overlay_2d::{
    begin_fgd_radius_drag, collect_fgd_helper_geometry, collect_fgd_sphere_handles,
    pick_fgd_radius_handle, update_fgd_radius_drag,
};
use crate::gui::host_models::{
    extract_map_skyname, to_blend_material_upload, to_texture_upload, to_view_model_asset,
};
use crate::gui::particle_viewport::{
    collect_map_particle_billboards, enqueue_map_particle_effects, session_bundle_to_view_effect,
};
use crate::gui::state::{DockTab, PlacementKind, ToolKind};
use crate::gui::studio_43b_state::{
    DEFAULT_PARTICLE_PREVIEW_YAW_DEG, DEFAULT_PROP_PREVIEW_YAW_DEG, StreamedPreviewModel,
    UiAction43b,
};
use crate::gui::viewport_input::ViewportInputFrame;
use crate::gui::workspace_host::StudioHost;

const MAX_ASSET_UPLOADS_PER_FRAME: usize = 8;

impl StudioHost {
    /// Dispatches `UiAction::Action43b(...)` cleanly outside `host_actions.rs`.
    pub(crate) fn try_execute_ui_action_43b(&mut self, action: &UiAction) -> bool {
        let UiAction::Action43b(sub) = action else {
            return false;
        };
        match sub.clone() {
            UiAction43b::ApplyAudioVfxToSelection { key, value } => {
                self.exec_apply_audio_vfx_to_selection(&key, &value);
            }
            UiAction43b::OpenAudioVfxBrowser(tab) => {
                self.ui_state.tool = ToolKind::Entity;
                self.ui_state.placement_kind = PlacementKind::AudioVfx;
                self.ui_state.dock_tab = DockTab::Build;
                self.ui_state.show_build_prefabs = false;
                self.ui_state.studio_43b.audio_vfx_tab = tab;
            }
            UiAction43b::RequestPropPreviewModel {
                key,
                model_path,
                skin,
            } => {
                if self.ui_state.studio_43b.preview_model(&key).is_none() {
                    self.ui_state.studio_43b.prop_preview_target_key = Some(key.clone());
                    let _ = self.asset_streamer.request_model(&key, &model_path, skin);
                    self.ui_state.studio_43b.streaming_pending =
                        self.asset_streamer.pending_count();
                }
            }
            UiAction43b::ResetPropPreviewYaw => {
                self.ui_state.studio_43b.prop_preview_yaw_deg = DEFAULT_PROP_PREVIEW_YAW_DEG;
            }
            UiAction43b::RequestParticleEffect(effect_name) => {
                let key = effect_name.trim().to_ascii_lowercase();
                if !key.is_empty() && self.ui_state.studio_43b.preview_particle(&key).is_none() {
                    self.ui_state.studio_43b.particle_preview_target_name = Some(key.clone());
                    let _ = self.asset_streamer.request_particle_effect(&key);
                    self.ui_state.studio_43b.streaming_pending =
                        self.asset_streamer.pending_count();
                }
            }
            UiAction43b::ToggleParticlePlay => {
                self.ui_state.studio_43b.toggle_particle_play();
                self.ui_state.studio_43b.particle_last_tick = u64::MAX;
            }
            UiAction43b::ReplayParticles => {
                self.ui_state.studio_43b.replay_particles();
                self.ui_state.studio_43b.particle_last_tick = u64::MAX;
            }
            UiAction43b::ResetParticlePreviewYaw => {
                self.ui_state.studio_43b.particle_preview_yaw_deg =
                    DEFAULT_PARTICLE_PREVIEW_YAW_DEG;
            }
        }
        true
    }

    /// Resets background streamer deduplication and Inspector preview caches on map reload.
    pub(crate) fn reset_43b_asset_cache(&mut self) {
        self.asset_streamer.clear_cache_tracking();
        self.ui_state.studio_43b.clear_preview_models();
        self.ui_state.studio_43b.streaming_pending = 0;
    }

    /// Non-blockingly queues skybox, brush textures, and entity models referenced by `map` onto
    /// the background `"omni-asset-streamer"` thread (zero VPK/MDL disk I/O on render thread).
    pub(crate) fn enqueue_map_assets_async(
        &mut self,
        map: &Map,
        renderer: &mut ViewRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let clear_sky = self.enqueue_map_assets_inner(map, renderer.skybox_name());
        if clear_sky {
            renderer.clear_skybox(device, queue);
        }
    }

    /// Enqueues missing map assets without requiring a GPU `ViewRenderer` (for headless tests).
    pub fn enqueue_map_assets_for_tests(&mut self) -> usize {
        let before = self.asset_streamer.pending_count();
        let arc = self.backend().session();
        let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self.enqueue_map_assets_inner(sess.map(), None);
        self.asset_streamer.pending_count().saturating_sub(before)
    }

    fn enqueue_map_assets_inner(&mut self, map: &Map, current_skybox: Option<&str>) -> bool {
        let catalog = global_asset_catalog();
        let mut should_clear_sky = false;

        if catalog.has_live_materials() {
            match extract_map_skyname(map) {
                Some(skyname) if current_skybox != Some(skyname.as_str()) => {
                    let _ = self.asset_streamer.request_skybox(&skyname);
                }
                None if current_skybox.is_some() => should_clear_sky = true,
                _ => {}
            }
            for block in map
                .blocks
                .iter()
                .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
            {
                for face in &block.faces {
                    if is_non_solid_tool_material(&face.material) {
                        continue;
                    }
                    let mat_key = canonical_material_key(&face.material);
                    if !self.uploaded_materials.contains(&mat_key) {
                        let _ = self.asset_streamer.request_texture(&face.material);
                    }
                }
            }
            for material in map.entities.iter().filter_map(overlay_material) {
                let _ = self.asset_streamer.request_decal(material);
            }
        }

        if catalog.has_live_models() {
            for entity in &map.entities {
                if entity.is_brush_entity() || entity.origin().is_none() {
                    continue;
                }
                let lookup_key = entity_model_lookup_key(entity);
                if self.attempted_models.contains(&lookup_key) {
                    continue;
                }
                let Some(mdl_path) =
                    catalog.resolve_entity_model_path(&entity.classname, &entity.properties)
                else {
                    self.attempted_models.insert(lookup_key);
                    continue;
                };
                self.attempted_models.insert(lookup_key.clone());
                let skin = entity_skin(entity);
                let _ = self
                    .asset_streamer
                    .request_model(&lookup_key, &mdl_path, skin);
            }
        }

        enqueue_map_particle_effects(map, &mut self.asset_streamer);
        self.ui_state.studio_43b.streaming_pending = self.asset_streamer.pending_count();
        should_clear_sky
    }

    /// Drains up to 8 ready decode events per frame, uploading to GPU and populating the
    /// Inspector 3D preview cache. Returns the number of uploaded assets.
    pub(crate) fn pump_asset_streamer(
        &mut self,
        renderer: &mut ViewRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> usize {
        let events = self.asset_streamer.drain_ready(MAX_ASSET_UPLOADS_PER_FRAME);
        let mut uploaded = 0usize;
        for event in events {
            match event {
                AssetStreamEvent::TextureReady { key, texture } => {
                    self.uploaded_materials.insert(canonical_material_key(&key));
                    renderer.upload_texture(
                        device,
                        queue,
                        &TextureUpload {
                            material: texture.material,
                            width: texture.width,
                            height: texture.height,
                            rgba8: texture.rgba8,
                        },
                    );
                    uploaded += 1;
                }
                AssetStreamEvent::DecalReady { decal, .. } => {
                    let size = decal.size_hu;
                    let upload = to_texture_upload(decal.texture);
                    self.ui_state
                        .surface_images
                        .decal_sizes
                        .insert(omni_view::decal_texture_key(&upload.material), size);
                    renderer.upload_decal_texture(device, queue, &upload, size);
                    uploaded += 1;
                }
                AssetStreamEvent::DecalMissing { .. } => {}
                AssetStreamEvent::BlendMaterialReady { key, material } => {
                    self.uploaded_materials.insert(canonical_material_key(&key));
                    renderer.upload_blend_material(
                        device,
                        queue,
                        &to_blend_material_upload(material),
                    );
                    uploaded += 1;
                }
                AssetStreamEvent::TextureMissing { key } => {
                    self.uploaded_materials.insert(canonical_material_key(&key));
                }
                AssetStreamEvent::SkyboxReady { skyname, skybox } => {
                    renderer.upload_skybox(
                        device,
                        queue,
                        &SkyboxUpload {
                            skyname,
                            face_size: skybox.face_size,
                            faces_rgba8: skybox.faces_rgba8,
                        },
                    );
                    uploaded += 1;
                }
                AssetStreamEvent::SkyboxMissing { .. } => {}
                AssetStreamEvent::ModelReady {
                    key,
                    mesh,
                    submesh_textures,
                } => {
                    let tex_uploads: Vec<TextureUpload> = submesh_textures
                        .into_iter()
                        .map(|t| TextureUpload {
                            material: t.material,
                            width: t.width,
                            height: t.height,
                            rgba8: t.rgba8,
                        })
                        .collect();
                    for tex in &tex_uploads {
                        let mat_key = canonical_material_key(&tex.material);
                        if self.uploaded_materials.insert(mat_key) {
                            renderer.upload_texture(device, queue, tex);
                        }
                    }
                    let view_asset = to_view_model_asset(key.clone(), mesh);
                    renderer.upload_model(view_asset.clone());
                    let evicted = self.ui_state.studio_43b.insert_preview_model(
                        key,
                        Arc::new(StreamedPreviewModel {
                            asset: view_asset,
                            textures: tex_uploads,
                        }),
                    );
                    for old_key in evicted {
                        self.asset_streamer.forget_model(&old_key);
                    }
                    uploaded += 1;
                }
                AssetStreamEvent::ModelMissing { .. } => {}
                AssetStreamEvent::ModelPhyReady { .. } => {
                    self.invalidate_cached_checks();
                    self.ui_state.studio_42b.diagnostics_61a.cached_ghost_rev = None;
                    self.ui_state.studio_42b.empires_61b.invalidate_phy_caches();
                    self.ui_state.studio_42b.tactics_62.invalidate_phy_caches();
                    self.bump_overlay();
                    uploaded += 1;
                }
                AssetStreamEvent::ParticleEffectReady { effect_name, data } => {
                    let streamed = session_bundle_to_view_effect(&data);
                    for tex in &streamed.textures {
                        let mat_key = canonical_material_key(&tex.material);
                        if self.uploaded_materials.insert(mat_key) {
                            renderer.upload_texture(device, queue, tex);
                        }
                    }
                    let evicted = self
                        .ui_state
                        .studio_43b
                        .insert_particle_effect(effect_name, Arc::new(streamed));
                    for old_key in evicted {
                        self.asset_streamer.forget_particle_effect(&old_key);
                    }
                    uploaded += 1;
                }
                AssetStreamEvent::ParticleEffectMissing { .. } => {}
            }
        }
        self.ui_state.studio_43b.streaming_pending = self.asset_streamer.pending_count();
        if uploaded > 0 {
            renderer.mark_dirty();
            self.bump_scene();
        }
        uploaded
    }

    /// Current number of queued/in-flight/undrained background asset decode requests.
    pub fn pending_asset_stream_count(&self) -> usize {
        self.asset_streamer.pending_count()
    }

    /// Releases one particle key from streamer deduplication tracking (for integration tests).
    pub fn forget_particle_effect_for_tests(&mut self, effect_name: &str) {
        self.asset_streamer.forget_particle_effect(effect_name);
    }

    /// Headless drain helper for `egui_kittest` tests: populates `streamed_preview_models`
    /// and updates `streaming_pending` without requiring a GPU `ViewRenderer`.
    pub fn drain_asset_streamer_for_tests(&mut self, max_events: usize) -> usize {
        let events = self.asset_streamer.drain_ready(max_events.max(1));
        let count = events.len();
        for event in events {
            match event {
                AssetStreamEvent::TextureReady { key, .. }
                | AssetStreamEvent::BlendMaterialReady { key, .. }
                | AssetStreamEvent::TextureMissing { key } => {
                    self.uploaded_materials.insert(canonical_material_key(&key));
                }
                AssetStreamEvent::ModelReady {
                    key,
                    mesh,
                    submesh_textures,
                } => {
                    let tex_uploads: Vec<TextureUpload> = submesh_textures
                        .into_iter()
                        .map(|t| TextureUpload {
                            material: t.material,
                            width: t.width,
                            height: t.height,
                            rgba8: t.rgba8,
                        })
                        .collect();
                    for tex in &tex_uploads {
                        self.uploaded_materials
                            .insert(canonical_material_key(&tex.material));
                    }
                    let view_asset = to_view_model_asset(key.clone(), mesh);
                    let evicted = self.ui_state.studio_43b.insert_preview_model(
                        key,
                        Arc::new(StreamedPreviewModel {
                            asset: view_asset,
                            textures: tex_uploads,
                        }),
                    );
                    for old_key in evicted {
                        self.asset_streamer.forget_model(&old_key);
                    }
                }
                AssetStreamEvent::DecalReady { decal, .. } => {
                    let key = omni_view::decal_texture_key(&decal.texture.material);
                    self.ui_state
                        .surface_images
                        .decal_sizes
                        .insert(key, decal.size_hu);
                }
                AssetStreamEvent::DecalMissing { .. } => {}
                AssetStreamEvent::ParticleEffectReady { effect_name, data } => {
                    let streamed = session_bundle_to_view_effect(&data);
                    for tex in &streamed.textures {
                        self.uploaded_materials
                            .insert(canonical_material_key(&tex.material));
                    }
                    let evicted = self
                        .ui_state
                        .studio_43b
                        .insert_particle_effect(effect_name, Arc::new(streamed));
                    for old_key in evicted {
                        self.asset_streamer.forget_particle_effect(&old_key);
                    }
                }
                AssetStreamEvent::ModelPhyReady { .. } => {
                    self.invalidate_cached_checks();
                    self.ui_state.studio_42b.diagnostics_61a.cached_ghost_rev = None;
                    self.ui_state.studio_42b.empires_61b.invalidate_phy_caches();
                    self.ui_state.studio_42b.tactics_62.invalidate_phy_caches();
                    self.bump_overlay();
                }
                AssetStreamEvent::ModelMissing { .. }
                | AssetStreamEvent::SkyboxReady { .. }
                | AssetStreamEvent::SkyboxMissing { .. }
                | AssetStreamEvent::ParticleEffectMissing { .. } => {}
            }
        }
        self.ui_state.studio_43b.streaming_pending = self.asset_streamer.pending_count();
        if count > 0 {
            self.bump_scene();
        }
        count
    }

    /// Syncs `OverlayState.fgd_helper_edges` and live `.pcf` `particle_billboards`.
    pub(crate) fn sync_43b_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        if self.is_playtest_active() {
            overlays.fgd_helper_edges.clear();
        } else {
            let (edges, _) = collect_fgd_helper_geometry(sess, &self.ui_state);
            overlays.fgd_helper_edges = edges;
        }
        let _ = collect_map_particle_billboards(
            sess,
            &self.ui_state,
            &mut overlays.particle_billboards,
        );
    }

    pub(crate) fn try_fgd_radius_drag_start(
        &mut self,
        sess: &Session,
        frame: &ViewportInputFrame,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        let Some((_, pane_rect, _)) = frame.panes.iter().find(|(v, _, _)| *v == view) else {
            return false;
        };
        let handles = collect_fgd_sphere_handles(sess, &self.ui_state);
        if handles.is_empty() {
            return false;
        }
        let cam = *self.cameras.get(view);
        let Some(handle) = pick_fgd_radius_handle(&cam, *pane_rect, aspect, norm, &handles) else {
            return false;
        };
        let Some(drag) = begin_fgd_radius_drag(handle, &cam) else {
            return false;
        };
        self.backend().gesture_gate().begin_gesture();
        self.ui_state.studio_43b.fgd_radius_drag = Some(drag);
        self.bump_scene();
        true
    }

    pub(crate) fn try_fgd_radius_drag_move(
        &mut self,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    ) -> bool {
        let Some(drag) = self.ui_state.studio_43b.fgd_radius_drag.as_mut() else {
            return false;
        };
        let cam = *self.cameras.get(view);
        if update_fgd_radius_drag(
            drag,
            &cam,
            norm,
            aspect,
            f64::from(self.ui_state.grid_size),
            ctrl,
        ) {
            self.bump_scene();
        }
        true
    }

    pub(crate) fn try_fgd_radius_drag_end(&mut self, sess: &mut Session) -> bool {
        let Some(drag) = self.ui_state.studio_43b.fgd_radius_drag.take() else {
            return false;
        };
        self.backend().gesture_gate().end_gesture();
        if (drag.live_radius - drag.start_radius).abs() > 1e-3 {
            let formatted = format!("{}", drag.live_radius.round() as i64);
            let cmd = Command::Set {
                target: drag.entity_id,
                properties: BTreeMap::from([(drag.property, formatted)]),
                remove: Vec::new(),
            };
            if let Err(err) = sess.apply(&[cmd]) {
                self.ui_state.compile_log.push(format!("FGD radius: {err}"));
            }
        }
        self.bump_scene();
        true
    }

    pub(crate) fn cancel_fgd_radius_drag(&mut self) {
        if self.ui_state.studio_43b.fgd_radius_drag.take().is_some() {
            self.backend().gesture_gate().end_gesture();
            self.bump_scene();
        }
    }

    fn exec_apply_audio_vfx_to_selection(&mut self, key: &str, value: &str) {
        let target_cls = match key {
            "message" => "ambient_generic",
            "soundscape" => "env_soundscape",
            "effect_name" => "info_particle_system",
            _ => return,
        };
        let arc = self.backend().session();
        let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let cmds: Vec<Command> = sess
            .selection()
            .into_iter()
            .filter(|id| {
                sess.map()
                    .entities
                    .iter()
                    .any(|e| &e.id == id && e.classname.eq_ignore_ascii_case(target_cls))
            })
            .map(|target| Command::Set {
                target,
                properties: BTreeMap::from([(key.to_owned(), value.to_owned())]),
                remove: Vec::new(),
            })
            .collect();
        if !cmds.is_empty() {
            if let Err(err) = sess.apply(&cmds) {
                self.ui_state.compile_log.push(format!("Audio/VFX: {err}"));
            } else {
                self.bump_scene();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use omni_mcp::LocalSessionBackend;
    use omni_session::Session;
    use omni_view::ViewModelAsset;

    use crate::gui::chrome::UiAction;
    use crate::gui::i18n::Lang;
    use crate::gui::studio_43b_state::{
        MAX_STREAMED_PREVIEW_MODELS, StreamedPreviewModel, UiAction43b,
    };
    use crate::gui::workspace_host::StudioHost;

    #[test]
    fn evicted_preview_model_can_be_re_requested_from_streamer() {
        let mut host = StudioHost::new(
            Arc::new(LocalSessionBackend::new(Session::new_in_memory())),
            Lang::De,
        );
        let first_key = "mdl:models/test/prop_00.mdl#0".to_owned();
        assert!(
            host.asset_streamer
                .request_model(&first_key, "models/test/prop_00.mdl", 0)
        );
        // Simulate filling > MAX_STREAMED_PREVIEW_MODELS so `first_key` is evicted by LRU.
        for i in 0..=MAX_STREAMED_PREVIEW_MODELS {
            let key = format!("mdl:models/test/prop_{i:02}.mdl#0");
            let evicted = host.ui_state.studio_43b.insert_preview_model(
                key.clone(),
                Arc::new(StreamedPreviewModel {
                    asset: ViewModelAsset {
                        key,
                        submeshes: Vec::new(),
                        bounds_min: [0.0; 3],
                        bounds_max: [1.0; 3],
                    },
                    textures: Vec::new(),
                }),
            );
            for old in evicted {
                host.asset_streamer.forget_model(&old);
            }
        }
        assert!(host.ui_state.studio_43b.preview_model(&first_key).is_none());
        let pending_before = host.pending_asset_stream_count();
        host.execute_ui_action(UiAction::Action43b(UiAction43b::RequestPropPreviewModel {
            key: first_key,
            model_path: "models/test/prop_00.mdl".to_owned(),
            skin: 0,
        }));
        assert_eq!(host.pending_asset_stream_count(), pending_before + 1);
    }
}
