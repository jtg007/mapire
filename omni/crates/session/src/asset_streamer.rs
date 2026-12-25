//! Lock-free background asset streaming worker for non-blocking viewport texture, model, and
//! skybox decoding (`omni-session`, Paket 4.3b).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};

use omni_source::DecodedSkybox;
use omni_terrain::synthesize_material_by_name;

use crate::asset_decals::SessionDecal;
use crate::asset_global::global_asset_catalog;
use crate::assets::{AssetCatalog, SessionModelMesh, SessionTexture};
use crate::assets_audio_vfx::SessionParticleBundle;
use crate::assets_blend::{SessionBlendMaterial, load_project_blend_material};

/// Request submitted from the render/UI thread to the background `"omni-asset-streamer"` worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetStreamRequest {
    Texture {
        material: String,
    },
    /// Overlay/decal version of a material, prepared for blending on a surface.
    Decal {
        material: String,
    },
    ProjectBlendMaterial {
        project_dir: Option<PathBuf>,
        material: String,
    },
    Model {
        key: String,
        model_path: String,
        skin: i32,
    },
    ModelPhy {
        model_path: String,
    },
    Skybox {
        skyname: String,
    },
    ParticleEffect {
        effect_name: String,
    },
    WarmAudioVfx,
}

/// Decoded asset or miss notification produced off-thread for frame-budgeted GPU upload.
#[derive(Debug, Clone)]
pub enum AssetStreamEvent {
    TextureReady {
        key: String,
        texture: SessionTexture,
    },
    BlendMaterialReady {
        key: String,
        material: SessionBlendMaterial,
    },
    TextureMissing {
        key: String,
    },
    DecalReady {
        key: String,
        decal: SessionDecal,
    },
    DecalMissing {
        key: String,
    },
    ModelReady {
        key: String,
        mesh: SessionModelMesh,
        submesh_textures: Vec<SessionTexture>,
    },
    ModelMissing {
        key: String,
    },
    ModelPhyReady {
        model_path: String,
    },
    SkyboxReady {
        skyname: String,
        skybox: DecodedSkybox,
    },
    SkyboxMissing {
        skyname: String,
    },
    ParticleEffectReady {
        effect_name: String,
        data: SessionParticleBundle,
    },
    ParticleEffectMissing {
        effect_name: String,
    },
}

/// Single-worker background decoder backed by [`global_asset_catalog`].
///
/// Spawns `"omni-asset-streamer"` lazily on the first queued request and never acquires a
/// `Session` mutex during disk/VPK/MDL I/O.
#[derive(Debug, Default)]
pub struct AssetStreamer {
    tx: Option<Sender<(u64, AssetStreamRequest)>>,
    rx: Option<Receiver<(u64, AssetStreamEvent)>>,
    worker: Option<JoinHandle<()>>,
    generation: Arc<AtomicU64>,
    requested_textures: BTreeSet<String>,
    requested_decals: BTreeSet<String>,
    requested_models: BTreeSet<String>,
    requested_phy: BTreeSet<String>,
    requested_skyboxes: BTreeSet<String>,
    requested_particles: BTreeSet<String>,
    audio_vfx_warmed: bool,
    pending: usize,
}

impl AssetStreamer {
    /// Creates an idle streamer; the background thread starts lazily on the first request.
    pub fn new() -> Self {
        Self::default()
    }

    /// Queues a material texture decode unless already requested or blank. Non-blocking.
    pub fn request_texture(&mut self, material: &str) -> bool {
        let key = normalize_material_key(material);
        if key.is_empty() || self.requested_textures.contains(&key) {
            return false;
        }
        let sent = self.send_request(AssetStreamRequest::Texture {
            material: key.clone(),
        });
        if sent {
            self.requested_textures.insert(key);
        }
        sent
    }

    /// Queues the decal version of `material` once. Non-blocking.
    pub fn request_decal(&mut self, material: &str) -> bool {
        let key = normalize_material_key(material);
        if key.is_empty() || self.requested_decals.contains(&key) {
            return false;
        }
        let sent = self.send_request(AssetStreamRequest::Decal {
            material: key.clone(),
        });
        if sent {
            self.requested_decals.insert(key);
        }
        sent
    }

    /// Queues an off-thread project-local or deterministic `omni_synth/` blend-material decode
    /// without touching disk on the UI thread. Non-blocking.
    pub fn request_project_blend_material(
        &mut self,
        project_dir: Option<PathBuf>,
        material: &str,
    ) -> bool {
        let key = normalize_material_key(material);
        if key.is_empty() || self.requested_textures.contains(&key) {
            return false;
        }
        let sent = self.send_request(AssetStreamRequest::ProjectBlendMaterial {
            project_dir,
            material: key.clone(),
        });
        if sent {
            self.requested_textures.insert(key);
        }
        sent
    }

    /// Queues a StudioMDL mesh + submesh texture decode unless `key` was already requested.
    /// Non-blocking.
    pub fn request_model(&mut self, key: &str, model_path: &str, skin: i32) -> bool {
        let trimmed_key = key.trim();
        let norm_path = normalize_model_path(model_path);
        if trimmed_key.is_empty()
            || norm_path.is_empty()
            || self.requested_models.contains(trimmed_key)
        {
            return false;
        }
        let owned_key = trimmed_key.to_owned();
        let sent = self.send_request(AssetStreamRequest::Model {
            key: owned_key.clone(),
            model_path: norm_path,
            skin: skin.max(0),
        });
        if sent {
            self.requested_models.insert(owned_key);
        }
        sent
    }

    /// Queues a `.phy` convex collision hull load into `AssetCatalog::phy_cache` off-thread.
    /// Non-blocking.
    pub fn request_model_phy(&mut self, model_path: &str) -> bool {
        let norm_path = normalize_model_path(model_path);
        if norm_path.is_empty()
            || norm_path.starts_with('*')
            || self.requested_phy.contains(&norm_path)
        {
            return false;
        }
        let sent = self.send_request(AssetStreamRequest::ModelPhy {
            model_path: norm_path.clone(),
        });
        if sent {
            self.requested_phy.insert(norm_path);
        }
        sent
    }

    /// Queues a 6-face skybox cubemap decode whenever `skyname` differs from the active/in-flight
    /// skybox (the GPU holds one cubemap at a time, so switching `A -> B -> A` must re-stream `A`).
    /// Non-blocking.
    pub fn request_skybox(&mut self, skyname: &str) -> bool {
        let key = skyname.trim().to_ascii_lowercase();
        if key.is_empty() || self.requested_skyboxes.contains(&key) {
            return false;
        }
        let sent = self.send_request(AssetStreamRequest::Skybox {
            skyname: key.clone(),
        });
        if sent {
            self.requested_skyboxes.clear();
            self.requested_skyboxes.insert(key);
        }
        sent
    }

    /// Queues a `.pcf` particle bundle + texture/sheet/VMT decode unless already requested or
    /// blank. Non-blocking.
    pub fn request_particle_effect(&mut self, effect_name: &str) -> bool {
        let key = effect_name.trim().to_ascii_lowercase();
        if key.is_empty() || self.requested_particles.contains(&key) {
            return false;
        }
        let sent = self.send_request(AssetStreamRequest::ParticleEffect {
            effect_name: key.clone(),
        });
        if sent {
            self.requested_particles.insert(key);
        }
        sent
    }

    /// Drains up to `max_events.max(1)` ready decode events from the active generation,
    /// discarding any stale events queued before [`Self::clear_cache_tracking`].
    pub fn drain_ready(&mut self, max_events: usize) -> Vec<AssetStreamEvent> {
        let cap = max_events.max(1);
        let cur_gen = self.generation.load(Ordering::Acquire);
        let mut out = Vec::new();
        let Some(rx) = &self.rx else {
            return out;
        };
        while out.len() < cap {
            match rx.try_recv() {
                Ok((evt_gen, event)) => {
                    if evt_gen == cur_gen {
                        self.pending = self.pending.saturating_sub(1);
                        out.push(event);
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.pending = 0;
                    break;
                }
            }
        }
        out
    }

    /// Returns the monotonic generation counter incremented by [`Self::clear_cache_tracking`].
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Number of queued/in-flight/undrained requests submitted since startup.
    pub fn pending_count(&self) -> usize {
        self.pending
    }

    /// Forgets one model key from deduplication tracking (e.g. after LRU preview eviction) so
    /// re-selecting the prop can stream it again without resetting the entire cache.
    pub fn forget_model(&mut self, key: &str) {
        let trimmed = key.trim();
        if !trimmed.is_empty() {
            self.requested_models.remove(trimmed);
        }
    }

    /// Forgets one particle effect key from deduplication tracking (e.g. after LRU eviction) so
    /// re-selecting or revisiting the effect can stream it again.
    pub fn forget_particle_effect(&mut self, effect_name: &str) {
        let key = effect_name.trim().to_ascii_lowercase();
        if !key.is_empty() {
            self.requested_particles.remove(&key);
        }
    }

    /// Resets request deduplication sets and bumps the worker generation so already-queued
    /// pre-reset loads are dropped instead of overwriting freshly hot-reloaded caches.
    pub fn clear_cache_tracking(&mut self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.pending = 0;
        self.requested_textures.clear();
        self.requested_decals.clear();
        self.requested_models.clear();
        self.requested_phy.clear();
        self.requested_skyboxes.clear();
        self.requested_particles.clear();
    }

    /// Warms `AudioVfxLibrary` once on the background worker thread without incrementing
    /// `pending_count()` (no loading HUD pill, zero UI-thread stall when opening `Audio/VFX`).
    pub fn warm_audio_vfx_background(&mut self) {
        if self.audio_vfx_warmed {
            return;
        }
        let cur_gen = self.generation.load(Ordering::Acquire);
        if let Some(tx) = self.ensure_worker()
            && tx.send((cur_gen, AssetStreamRequest::WarmAudioVfx)).is_ok()
        {
            self.audio_vfx_warmed = true;
        }
    }

    fn ensure_worker(&mut self) -> Option<&Sender<(u64, AssetStreamRequest)>> {
        if self.tx.is_none() {
            let (req_tx, req_rx) = mpsc::channel::<(u64, AssetStreamRequest)>();
            let (evt_tx, evt_rx) = mpsc::channel::<(u64, AssetStreamEvent)>();
            let gen_counter = Arc::clone(&self.generation);
            let worker = thread::Builder::new()
                .name("omni-asset-streamer".to_owned())
                .spawn(move || worker_loop(req_rx, evt_tx, gen_counter))
                .ok()?;
            self.tx = Some(req_tx);
            self.rx = Some(evt_rx);
            self.worker = Some(worker);
        }
        self.tx.as_ref()
    }

    fn send_request(&mut self, req: AssetStreamRequest) -> bool {
        let cur_gen = self.generation.load(Ordering::Acquire);
        let Some(tx) = self.ensure_worker() else {
            return false;
        };
        match tx.send((cur_gen, req)) {
            Ok(()) => {
                self.pending = self.pending.saturating_add(1);
                true
            }
            Err(_) => {
                // Worker exited unexpectedly; tear down broken handles so callers fail cleanly.
                self.shutdown_worker();
                false
            }
        }
    }

    fn shutdown_worker(&mut self) {
        self.pending = 0;
        drop(self.tx.take());
        drop(self.rx.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for AssetStreamer {
    fn drop(&mut self) {
        self.shutdown_worker();
    }
}

fn worker_loop(
    rx: Receiver<(u64, AssetStreamRequest)>,
    tx: Sender<(u64, AssetStreamEvent)>,
    generation: Arc<AtomicU64>,
) {
    while let Ok((req_gen, req)) = rx.recv() {
        // Looked up per request: the catalog is replaced when the user picks another game folder.
        let catalog = global_asset_catalog();
        if matches!(req, AssetStreamRequest::WarmAudioVfx) {
            let _ = catalog.audio_vfx();
            continue;
        }
        if req_gen != generation.load(Ordering::Acquire) {
            continue;
        }
        let event = process_request(catalog, req);
        if req_gen != generation.load(Ordering::Acquire) {
            continue;
        }
        if tx.send((req_gen, event)).is_err() {
            break;
        }
    }
}

fn process_request(catalog: &AssetCatalog, req: AssetStreamRequest) -> AssetStreamEvent {
    match req {
        AssetStreamRequest::WarmAudioVfx => unreachable!("handled before process_request"),
        AssetStreamRequest::Texture { material } => {
            if material.starts_with("omni_synth/")
                && let Some(synth) = synthesize_material_by_name(&material, 256)
            {
                return AssetStreamEvent::BlendMaterialReady {
                    key: material,
                    material: synth_set_to_session_blend(synth),
                };
            }
            match catalog.load_blend_material(&material) {
                Some(blend) if blend.base2.is_some() || blend.blend_modulate.is_some() => {
                    AssetStreamEvent::BlendMaterialReady {
                        key: material,
                        material: blend,
                    }
                }
                Some(blend) => AssetStreamEvent::TextureReady {
                    key: material,
                    texture: blend.base,
                },
                None => AssetStreamEvent::TextureMissing { key: material },
            }
        }
        AssetStreamRequest::Decal { material } => match catalog.load_decal(&material) {
            Some(decal) => AssetStreamEvent::DecalReady {
                key: material,
                decal,
            },
            None => AssetStreamEvent::DecalMissing { key: material },
        },
        AssetStreamRequest::ProjectBlendMaterial {
            project_dir,
            material,
        } => {
            let loaded = project_dir
                .as_deref()
                .and_then(|dir| load_project_blend_material(dir, &material))
                .or_else(|| {
                    synthesize_material_by_name(&material, 256).map(synth_set_to_session_blend)
                });
            match loaded {
                Some(blend) => AssetStreamEvent::BlendMaterialReady {
                    key: material,
                    material: blend,
                },
                None => AssetStreamEvent::TextureMissing { key: material },
            }
        }
        AssetStreamRequest::Model {
            key,
            model_path,
            skin,
        } => match catalog.load_model_mesh(&model_path, skin) {
            Some(mesh) => {
                let mut seen = BTreeSet::new();
                let mut submesh_textures = Vec::new();
                for sub in &mesh.submeshes {
                    let mat_key = normalize_material_key(&sub.material);
                    if !mat_key.is_empty()
                        && seen.insert(mat_key)
                        && let Some(tex) = catalog.load_texture_rgba(&sub.material)
                    {
                        submesh_textures.push(tex);
                    }
                }
                AssetStreamEvent::ModelReady {
                    key,
                    mesh,
                    submesh_textures,
                }
            }
            None => AssetStreamEvent::ModelMissing { key },
        },
        AssetStreamRequest::ModelPhy { model_path } => {
            let _ = catalog.load_model_phy(&model_path);
            AssetStreamEvent::ModelPhyReady { model_path }
        }
        AssetStreamRequest::Skybox { skyname } => match catalog.load_skybox_cubemap(&skyname) {
            Some(skybox) => AssetStreamEvent::SkyboxReady { skyname, skybox },
            None => AssetStreamEvent::SkyboxMissing { skyname },
        },
        AssetStreamRequest::ParticleEffect { effect_name } => {
            match catalog.load_particle_effect(&effect_name) {
                Some(data) => AssetStreamEvent::ParticleEffectReady { effect_name, data },
                None => AssetStreamEvent::ParticleEffectMissing { effect_name },
            }
        }
    }
}

fn normalize_material_key(material: &str) -> String {
    material.trim().replace('\\', "/").to_ascii_lowercase()
}

fn normalize_model_path(model_path: &str) -> String {
    model_path
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

fn synth_set_to_session_blend(set: omni_terrain::SynthesizedTextureSet) -> SessionBlendMaterial {
    SessionBlendMaterial {
        material: set.material_name,
        base: SessionTexture {
            material: set.base1_name,
            width: set.size,
            height: set.size,
            rgba8: set.base1_rgba8,
        },
        base2: Some(SessionTexture {
            material: set.base2_name,
            width: set.size,
            height: set.size,
            rgba8: set.base2_rgba8,
        }),
        blend_modulate: Some(SessionTexture {
            material: set.modulate_name,
            width: set.size,
            height: set.size,
            rgba8: set.modulate_rgba8,
        }),
        base_transform: [1.0, 1.0, 0.0, 0.0],
        base2_transform: [1.0, 1.0, 0.0, 0.0],
        blend_mask_transform: [1.0, 1.0, 0.0, 0.0],
        seamless_scale: None,
    }
}
