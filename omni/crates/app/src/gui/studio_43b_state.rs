//! Transient UI state, LRU preview cache, and action enum for Paket 4.3b (`omni-app`).

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use omni_session::SoundCategory;
use omni_view::{TextureUpload, ViewModelAsset, ViewParticleEffect};

/// Maximum decoded StudioMDL preview models retained in memory for the Right Inspector card.
pub(crate) const MAX_STREAMED_PREVIEW_MODELS: usize = 32;

/// Maximum decoded `.pcf` particle effects retained in memory for viewport & preview cards.
pub(crate) const MAX_STREAMED_PARTICLE_EFFECTS: usize = 24;

/// Default yaw angle (degrees) for the 3D StudioMDL Inspector preview camera.
pub(crate) const DEFAULT_PROP_PREVIEW_YAW_DEG: f64 = 35.0;

/// Default yaw angle (degrees) for the 3D `.pcf` particle preview camera.
pub(crate) const DEFAULT_PARTICLE_PREVIEW_YAW_DEG: f64 = 35.0;

/// Default simulation timestamp (seconds) when particle preview is paused without replay.
pub(crate) const DEFAULT_PARTICLE_PAUSED_SEC: f64 = 0.45;

/// Active sub-tab inside the Audio / Soundscape / `.pcf` Particle Browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AudioVfxTab {
    #[default]
    Sounds,
    Soundscapes,
    Particles,
}

/// Active interactive drag state for an FGD `sphere(...)` or `light_spot` cone distance handle.
#[derive(Debug, Clone, PartialEq)]
pub struct FgdRadiusDragState {
    pub entity_id: String,
    pub property: String,
    pub origin: [f64; 3],
    pub start_radius: f64,
    pub live_radius: f64,
    pub handle_dir: [f64; 3],
    pub color: [f32; 4],
    pub drag_plane_normal: [f64; 3],
}

/// Streamed StudioMDL geometry + decoded submesh textures reused by the Inspector 3D preview card.
#[derive(Debug, Clone)]
pub struct StreamedPreviewModel {
    pub asset: ViewModelAsset,
    pub textures: Vec<TextureUpload>,
}

/// Streamed `.pcf` particle effect layers + decoded sprite textures reused by viewport & cards.
#[derive(Debug, Clone)]
pub struct StreamedParticleEffect {
    pub effect: ViewParticleEffect,
    pub textures: Vec<TextureUpload>,
}

/// Sub-actions emitted by Paket 4.3b UI widgets (`Audio/VFX`, `Prop Preview`, `Particle Preview`).
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction43b {
    ApplyAudioVfxToSelection {
        key: String,
        value: String,
    },
    OpenAudioVfxBrowser(AudioVfxTab),
    RequestPropPreviewModel {
        key: String,
        model_path: String,
        skin: i32,
    },
    ResetPropPreviewYaw,
    RequestParticleEffect(String),
    ToggleParticlePlay,
    ReplayParticles,
    ResetParticlePreviewYaw,
}

/// Non-persistent UI state owned by [`crate::gui::state::EditorUiState`] for Paket 4.3b features.
#[derive(Debug, Clone)]
pub struct Studio43bState {
    pub streaming_pending: usize,
    pub fgd_radius_drag: Option<FgdRadiusDragState>,
    pub audio_vfx_tab: AudioVfxTab,
    pub audio_vfx_query: String,
    pub sound_category: Option<SoundCategory>,
    pub active_sound: String,
    pub active_soundscape: String,
    pub active_particle: String,
    pub prop_preview_yaw_deg: f64,
    pub prop_preview_target_key: Option<String>,
    pub streamed_preview_models: BTreeMap<String, Arc<StreamedPreviewModel>>,
    preview_lru_order: VecDeque<String>,
    pub particle_playing: bool,
    pub particle_time_origin: Instant,
    pub particle_paused_sec: f64,
    pub particle_preview_yaw_deg: f64,
    pub particle_preview_target_name: Option<String>,
    pub particle_last_tick: u64,
    pub streamed_particles: BTreeMap<String, Arc<StreamedParticleEffect>>,
    particle_lru_order: VecDeque<String>,
}

impl Default for Studio43bState {
    fn default() -> Self {
        Self {
            streaming_pending: 0,
            fgd_radius_drag: None,
            audio_vfx_tab: AudioVfxTab::Sounds,
            audio_vfx_query: String::new(),
            sound_category: None,
            active_sound: String::new(),
            active_soundscape: String::new(),
            active_particle: String::new(),
            prop_preview_yaw_deg: DEFAULT_PROP_PREVIEW_YAW_DEG,
            prop_preview_target_key: None,
            streamed_preview_models: BTreeMap::new(),
            preview_lru_order: VecDeque::new(),
            particle_playing: true,
            particle_time_origin: Instant::now(),
            particle_paused_sec: DEFAULT_PARTICLE_PAUSED_SEC,
            particle_preview_yaw_deg: DEFAULT_PARTICLE_PREVIEW_YAW_DEG,
            particle_preview_target_name: None,
            particle_last_tick: 0,
            streamed_particles: BTreeMap::new(),
            particle_lru_order: VecDeque::new(),
        }
    }
}

impl Studio43bState {
    /// Stores a streamed StudioMDL preview model in the bounded LRU cache (`<= 32` entries),
    /// returning any evicted keys so the caller can release streamer deduplication tracking.
    pub fn insert_preview_model(
        &mut self,
        key: String,
        model: Arc<StreamedPreviewModel>,
    ) -> Vec<String> {
        self.preview_lru_order.retain(|existing| existing != &key);
        self.preview_lru_order.push_back(key.clone());
        self.streamed_preview_models.insert(key, model);
        let mut evicted = Vec::new();
        while self.preview_lru_order.len() > MAX_STREAMED_PREVIEW_MODELS {
            if let Some(oldest) = self.preview_lru_order.pop_front() {
                self.streamed_preview_models.remove(&oldest);
                if self.prop_preview_target_key.as_deref() == Some(oldest.as_str()) {
                    self.prop_preview_target_key = None;
                }
                evicted.push(oldest);
            }
        }
        evicted
    }

    /// Looks up a previously streamed preview model without touching disk or VPK archives.
    pub fn preview_model(&self, key: &str) -> Option<&Arc<StreamedPreviewModel>> {
        self.streamed_preview_models.get(key)
    }

    /// Stores a streamed `.pcf` particle effect in the bounded LRU cache (`<= 24` entries),
    /// returning any evicted lowercase keys so the caller can release streamer deduplication.
    pub fn insert_particle_effect(
        &mut self,
        effect_name: String,
        effect: Arc<StreamedParticleEffect>,
    ) -> Vec<String> {
        let key = effect_name.trim().to_ascii_lowercase();
        if key.is_empty() {
            return Vec::new();
        }
        self.particle_lru_order.retain(|existing| existing != &key);
        self.particle_lru_order.push_back(key.clone());
        self.streamed_particles.insert(key, effect);
        let mut evicted = Vec::new();
        while self.particle_lru_order.len() > MAX_STREAMED_PARTICLE_EFFECTS {
            if let Some(oldest) = self.particle_lru_order.pop_front() {
                self.streamed_particles.remove(&oldest);
                if self.particle_preview_target_name.as_deref() == Some(oldest.as_str()) {
                    self.particle_preview_target_name = None;
                }
                evicted.push(oldest);
            }
        }
        evicted
    }

    /// Looks up a previously streamed particle effect (case-insensitive) without disk I/O.
    pub fn preview_particle(&self, effect_name: &str) -> Option<&Arc<StreamedParticleEffect>> {
        let key = effect_name.trim().to_ascii_lowercase();
        self.streamed_particles.get(&key)
    }

    /// Current particle simulation timestamp (frozen at `particle_paused_sec` when paused).
    pub fn particle_sim_time_sec(&self) -> f64 {
        if self.particle_playing {
            self.particle_paused_sec + self.particle_time_origin.elapsed().as_secs_f64()
        } else {
            self.particle_paused_sec
        }
    }

    /// Pauses particle simulation deterministically at `time_sec`.
    pub fn set_particle_paused_at(&mut self, time_sec: f64) {
        self.particle_playing = false;
        self.particle_paused_sec = if time_sec.is_finite() {
            time_sec.max(0.0)
        } else {
            0.0
        };
        self.particle_time_origin = Instant::now();
    }

    /// Toggles particle playback, freezing exact current simulation time on pause.
    pub fn toggle_particle_play(&mut self) {
        if self.particle_playing {
            self.particle_paused_sec = self.particle_sim_time_sec();
            self.particle_playing = false;
        } else {
            self.particle_time_origin = Instant::now();
            self.particle_playing = true;
        }
    }

    /// Rewinds particle simulation to `t = 0.0` and resumes playback.
    pub fn replay_particles(&mut self) {
        self.particle_paused_sec = 0.0;
        self.particle_time_origin = Instant::now();
        self.particle_playing = true;
        self.particle_last_tick = u64::MAX;
    }

    /// Clears all cached streamed preview models, particle effects, and pending targets.
    pub fn clear_preview_models(&mut self) {
        self.streamed_preview_models.clear();
        self.preview_lru_order.clear();
        self.prop_preview_target_key = None;
        self.streamed_particles.clear();
        self.particle_lru_order.clear();
        self.particle_preview_target_name = None;
    }

    /// Returns the live dragged radius override when dragging `(entity_id, property)`.
    pub fn active_radius_override(&self, entity_id: &str, property: &str) -> Option<f64> {
        let drag = self.fgd_radius_drag.as_ref()?;
        if drag.entity_id == entity_id && drag.property.eq_ignore_ascii_case(property) {
            Some(drag.live_radius)
        } else {
            None
        }
    }
}
