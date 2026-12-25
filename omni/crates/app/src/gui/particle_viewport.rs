//! Conversion from streamed `.pcf` bundles to `omni-view` particle layers and live map
//! billboard collection for the 3D viewport (zero disk I/O, cycle-safe, deterministic).

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_session::{AssetStreamer, Entity, Map, PcfSystemDef, Session, SessionParticleBundle};
use omni_view::{
    ParticleBillboard, TextureUpload, ViewParticleEffect, ViewParticleLayerDef,
    canonical_material_key, evaluate_particle_effect, parse_source_angles,
};

use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::effective_hidden_ids;
use crate::gui::studio_43b_state::StreamedParticleEffect;

const MAX_CHILD_DEPTH: usize = 3;
const MAX_PARTICLE_LAYERS: usize = 32;
const ADDITIVE_KEYWORDS: &[&str] = &[
    "fire",
    "flame",
    "bloom",
    "flash",
    "glow",
    "spark",
    "laser",
    "beam",
    "muzzle",
    "shockwave",
    "additive",
];

/// Converts a streamed [`SessionParticleBundle`] into a cached [`StreamedParticleEffect`].
/// Recursively flattens `root` + `children` with accumulated `delay` (depth `<= 3`, cycle-safe).
pub(crate) fn session_bundle_to_view_effect(
    data: &SessionParticleBundle,
) -> StreamedParticleEffect {
    let by_name: BTreeMap<String, &PcfSystemDef> = data
        .bundle
        .systems
        .iter()
        .filter(|s| !s.name.trim().is_empty())
        .map(|s| (s.name.trim().to_ascii_lowercase(), s))
        .collect();

    let mut layers = Vec::new();
    let mut visiting = BTreeSet::new();
    let root_key = data.bundle.root.trim().to_ascii_lowercase();
    if by_name.contains_key(&root_key) {
        visit_system(
            &root_key,
            0.0,
            0,
            &mut visiting,
            &by_name,
            data,
            &mut layers,
        );
    } else {
        for sys in data.bundle.systems.iter().take(MAX_PARTICLE_LAYERS) {
            layers.push(convert_system_layer(sys, 0.0, data));
        }
    }

    let textures: Vec<TextureUpload> = data
        .textures
        .iter()
        .map(|t| TextureUpload {
            material: normalize_particle_mat_key(&t.material),
            width: t.width,
            height: t.height,
            rgba8: t.rgba8.clone(),
        })
        .collect();

    let d = &data.bundle;
    let name = if data.effect_name.trim().is_empty() {
        &d.root
    } else {
        &data.effect_name
    };
    let effect = ViewParticleEffect {
        name: name.clone(),
        layers,
    };
    StreamedParticleEffect { effect, textures }
}

/// Returns the trimmed non-empty `effect_name` property (case-insensitive key) of an entity.
pub(crate) fn entity_effect_name(entity: &Entity) -> Option<String> {
    entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("effect_name"))
        .map(|(_, v)| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

/// Non-blockingly queues all `.pcf` particle effects referenced by `info_particle_system` entities.
pub(crate) fn enqueue_map_particle_effects(map: &Map, streamer: &mut AssetStreamer) {
    for entity in &map.entities {
        if !entity
            .classname
            .eq_ignore_ascii_case("info_particle_system")
        {
            continue;
        }
        if let Some(effect_name) = entity_effect_name(entity) {
            let _ = streamer.request_particle_effect(&effect_name);
        }
    }
}

/// Evaluates visible active `info_particle_system` entities into `out`.
/// Returns `true` if any active visible particle entity exists (even while streaming).
pub(crate) fn collect_map_particle_billboards(
    session: &Session,
    ui_state: &EditorUiState,
    out: &mut Vec<ParticleBillboard>,
) -> bool {
    out.clear();
    let map = session.map();
    if !map
        .entities
        .iter()
        .any(|e| e.classname.eq_ignore_ascii_case("info_particle_system"))
    {
        return false;
    }
    let hidden = effective_hidden_ids(session, &ui_state.studio_42b);
    let selected = session.selection();
    let cut_z = ui_state.studio_43a.z_cutaway_max;
    let time_sec = ui_state.studio_43b.particle_sim_time_sec();
    let mut any_active = false;
    for entity in &map.entities {
        let Some((origin, fx_name)) =
            active_visible_particle_entity(entity, &hidden, &selected, cut_z)
        else {
            continue;
        };
        any_active = true;
        if let Some(streamed) = ui_state.studio_43b.preview_particle(&fx_name) {
            let angles = parse_source_angles(&entity.properties);
            evaluate_particle_effect(
                &streamed.effect,
                origin,
                angles,
                time_sec,
                fnv1a_u64(&entity.id),
                out,
            );
        }
    }
    any_active
}

/// Fast check for `StudioHost::draw_ui`: no 30 Hz bumps without active streamed particles.
pub(crate) fn has_active_streamed_map_particles(
    session: &Session,
    ui_state: &EditorUiState,
) -> bool {
    let map = session.map();
    if ui_state.studio_43b.streamed_particles.is_empty()
        || !map
            .entities
            .iter()
            .any(|e| e.classname.eq_ignore_ascii_case("info_particle_system"))
    {
        return false;
    }
    let hidden = effective_hidden_ids(session, &ui_state.studio_42b);
    let selected = session.selection();
    let cut_z = ui_state.studio_43a.z_cutaway_max;
    map.entities.iter().any(|e| {
        active_visible_particle_entity(e, &hidden, &selected, cut_z)
            .is_some_and(|(_, name)| ui_state.studio_43b.preview_particle(&name).is_some())
    })
}

fn active_visible_particle_entity(
    entity: &Entity,
    hidden: &BTreeSet<String>,
    selected: &[String],
    cut_z: Option<f64>,
) -> Option<(DVec3, String)> {
    if !entity
        .classname
        .eq_ignore_ascii_case("info_particle_system")
        || hidden.contains(&entity.id)
    {
        return None;
    }
    let origin = entity.origin()?;
    if !origin.is_finite() || cut_z.is_some_and(|max_z| origin.z > max_z) {
        return None;
    }
    let is_selected = selected.iter().any(|id| id == &entity.id);
    let inactive = entity
        .properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("start_active"))
        .is_some_and(|(_, v)| v.trim() == "0");
    if inactive && !is_selected {
        return None;
    }
    Some((origin, entity_effect_name(entity)?))
}

fn visit_system(
    key: &str,
    acc_delay: f32,
    depth: usize,
    visiting: &mut BTreeSet<String>,
    by_name: &BTreeMap<String, &PcfSystemDef>,
    data: &SessionParticleBundle,
    out_layers: &mut Vec<ViewParticleLayerDef>,
) {
    if depth > MAX_CHILD_DEPTH || out_layers.len() >= MAX_PARTICLE_LAYERS || visiting.contains(key)
    {
        return;
    }
    let Some(&sys) = by_name.get(key) else {
        return;
    };
    visiting.insert(key.to_owned());
    out_layers.push(convert_system_layer(sys, acc_delay, data));
    let r = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    for ch in &sys.children {
        let ck = ch.name.trim().to_ascii_lowercase();
        visit_system(
            &ck,
            acc_delay + r(ch.delay),
            depth + 1,
            visiting,
            by_name,
            data,
            out_layers,
        );
    }
    visiting.remove(key);
}

fn convert_system_layer(
    sys: &PcfSystemDef,
    delay: f32,
    data: &SessionParticleBundle,
) -> ViewParticleLayerDef {
    let mat_key = normalize_particle_mat_key(&sys.material);
    let (additive, overbright) = resolve_blend_flags(&mat_key, &sys.name, data);
    let sprite_frames = resolve_sprite_frames(data, &mat_key, sys.sequence_min);
    let (spawn_radius_min, spawn_radius_max, spawn_bias) = resolve_spawn_volume(sys);
    let (r0, r1) = (
        sys.rotation_initial + sys.rotation_offset_min,
        sys.rotation_initial + sys.rotation_offset_max,
    );
    let trail_len = if sys.trail_max_length.is_finite() && sys.trail_max_length > 1.0 {
        sys.trail_max_length.clamp(2.0, 256.0)
    } else if sys.trail_max_length.is_finite() && sys.trail_max_length > 0.0 {
        sys.trail_max_length.clamp(0.01, 1.0)
    } else {
        0.06
    };

    ViewParticleLayerDef {
        name: sys.name.clone(),
        material: mat_key,
        delay,
        additive,
        overbright,
        base_color: sys.color,
        color1: sys.color1,
        color2: sys.color2,
        base_radius: sys.radius,
        radius_min: sys.radius_min,
        radius_max: sys.radius_max,
        radius_start_scale: sys.radius_start_scale,
        radius_end_scale: sys.radius_end_scale,
        alpha_min: sys.alpha_min,
        alpha_max: sys.alpha_max,
        start_alpha: sys.start_alpha,
        end_alpha: sys.end_alpha,
        fade_in_end: sys.end_fade_in_time,
        fade_out_start: sys.start_fade_out_time,
        max_particles: sys.max_particles,
        emit_rate: sys.emission_rate,
        emit_duration: sys.emission_duration,
        emit_start_time: sys.emission_start_time,
        burst_count: sys.instant_count.max(sys.initial_particles),
        lifetime_min: sys.lifetime_min,
        lifetime_max: sys.lifetime_max,
        spawn_radius_min,
        spawn_radius_max,
        spawn_bias,
        speed_min: sys.speed_min,
        speed_max: sys.speed_max,
        local_vel_min: sys.velocity_min,
        local_vel_max: sys.velocity_max,
        gravity: sys.gravity,
        drag: sys.drag,
        rotation_min_deg: r0.min(r1),
        rotation_max_deg: r0.max(r1),
        spin_deg_per_sec: sys.spin_rate_degrees,
        sprite_frames,
        anim_rate: sys.animation_rate,
        anim_fit_lifetime: sys.animation_fit_lifetime,
        is_trail: sys.is_trail,
        trail_length_scale: trail_len,
    }
}

fn resolve_sprite_frames(data: &SessionParticleBundle, mat_key: &str, seq: u32) -> Vec<[f32; 4]> {
    let Some((_, sh)) = data
        .sprite_sheets
        .iter()
        .find(|(k, _)| normalize_particle_mat_key(k) == mat_key)
    else {
        return Vec::new();
    };
    sh.sequences
        .get(&seq)
        .or_else(|| sh.sequences.get(&0))
        .or_else(|| sh.sequences.values().next())
        .cloned()
        .unwrap_or_default()
}

fn resolve_blend_flags(
    mat_key: &str,
    system_name: &str,
    data: &SessionParticleBundle,
) -> (bool, f32) {
    let lookup = data
        .vmt_flags
        .iter()
        .find(|(k, _)| normalize_particle_mat_key(k) == mat_key)
        .map(|(_, &flags)| flags);
    match lookup {
        Some((add, ob)) => (add, ob),
        None => (is_additive_fallback(mat_key, system_name), 1.0),
    }
}

fn is_additive_fallback(mat_key: &str, system_name: &str) -> bool {
    let name_lower = system_name.to_ascii_lowercase();
    ADDITIVE_KEYWORDS
        .iter()
        .any(|kw| mat_key.contains(kw) || name_lower.contains(kw))
}

fn resolve_spawn_volume(sys: &PcfSystemDef) -> (f32, f32, [f32; 3]) {
    if sys.spawn_distance_max > 0.0 {
        return (
            sys.spawn_distance_min.max(0.0),
            sys.spawn_distance_max,
            sys.spawn_distance_bias,
        );
    }
    let half = [0, 1, 2].map(|i| (sys.spawn_box_max[i] - sys.spawn_box_min[i]).abs() * 0.5);
    let max_h = half[0].max(half[1]).max(half[2]);
    if max_h.is_finite() && max_h > 0.0 {
        return (0.0, max_h, half.map(|c| c / max_h));
    }
    (0.0, 0.0, sys.spawn_distance_bias)
}

fn normalize_particle_mat_key(raw: &str) -> String {
    let norm = canonical_material_key(raw);
    let trimmed = norm.trim_start_matches('/');
    let stripped = trimmed.strip_prefix("materials/").unwrap_or(trimmed);
    stripped.strip_suffix(".vmt").unwrap_or(stripped).to_owned()
}

fn fnv1a_u64(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}
