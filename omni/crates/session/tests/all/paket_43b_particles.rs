//! Integration tests for Wave 2 `.pcf` particle bundle loading and async streaming in `omni-session`.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use omni_session::{
    AssetStreamEvent, AssetStreamRequest, AssetStreamer, PcfChildRef, PcfSystemBundle,
    PcfSystemDef, Session, SessionParticleBundle, VtfSpriteSheet,
};

fn drain_all_until(streamer: &mut AssetStreamer, timeout: Duration) -> Vec<AssetStreamEvent> {
    let deadline = Instant::now() + timeout;
    let mut events = Vec::new();
    while streamer.pending_count() > 0 && Instant::now() < deadline {
        let batch = streamer.drain_ready(8);
        if batch.is_empty() {
            std::thread::sleep(Duration::from_millis(5));
        } else {
            events.extend(batch);
        }
    }
    events
}

#[test]
fn session_load_particle_effect_returns_bundle_and_vmt_flags() {
    // Verify re-exported Wave 1 DTOs remain accessible via `omni_session`.
    let _: Option<PcfChildRef> = None;
    let _: Option<PcfSystemBundle> = None;
    let _: Option<PcfSystemDef> = None;
    let _: Option<VtfSpriteSheet> = None;

    let session = Session::new_in_memory();
    assert!(session.load_particle_effect("   ").is_none());
    assert!(
        session
            .load_particle_effect("omni_nonexistent_effect_43b")
            .is_none()
    );

    let data: SessionParticleBundle = session
        .load_particle_effect("building_damage")
        .expect("building_damage bundle");
    assert_eq!(data.effect_name.to_ascii_lowercase(), "building_damage");
    assert_eq!(data.bundle.root.to_ascii_lowercase(), "building_damage");

    let names: BTreeSet<String> = data
        .bundle
        .systems
        .iter()
        .map(|s| s.name.to_ascii_lowercase())
        .collect();
    assert!(names.contains("building_damage"), "missing root: {names:?}");
    assert!(
        names.contains("building_flame"),
        "missing building_flame: {names:?}"
    );
    assert!(
        names.contains("building_bloom"),
        "missing building_bloom: {names:?}"
    );

    // Every unique non-empty system material has a `vmt_flags` entry and deduped textures.
    let mut tex_names = BTreeSet::new();
    for tex in &data.textures {
        assert!(tex.width > 0 && tex.height > 0);
        assert_eq!(tex.rgba8.len(), (tex.width * tex.height * 4) as usize);
        assert!(
            tex_names.insert(tex.material.to_ascii_lowercase()),
            "duplicate texture for {}",
            tex.material
        );
    }

    let fire_mat = "particle/fire_burning_character/fire_burning_character_depthblend";
    if session.assets().has_live_materials() {
        let &(additive, overbright) = data
            .vmt_flags
            .get(fire_mat)
            .unwrap_or_else(|| panic!("missing vmt_flags for {fire_mat}: {:?}", data.vmt_flags));
        assert!(additive, "expected additive=true for {fire_mat}");
        assert!(
            overbright > 1.0,
            "expected overbright > 1.0 for {fire_mat}, got {overbright}"
        );
    } else {
        // Offline / Wine without VPKs omits unread VMTs so per-layer additive fallback activates.
        assert!(!data.vmt_flags.contains_key(fire_mat));
    }
}

#[test]
fn asset_streamer_particles_dedup_async_forget_missing_and_drop() {
    let req = AssetStreamRequest::ParticleEffect {
        effect_name: "building_damage".to_owned(),
    };
    assert_eq!(req, req.clone());

    let mut streamer = AssetStreamer::new();
    assert!(!streamer.request_particle_effect("   "));
    assert_eq!(streamer.pending_count(), 0);

    let miss_key = "omni_nonexistent_particle_43b";
    assert!(streamer.request_particle_effect("Building_Damage"));
    assert!(!streamer.request_particle_effect("building_damage"));
    assert!(streamer.request_particle_effect(miss_key));
    assert!(!streamer.request_particle_effect("OMNI_NONEXISTENT_PARTICLE_43B"));
    assert_eq!(streamer.pending_count(), 2);

    let events = drain_all_until(&mut streamer, Duration::from_secs(15));
    assert_eq!(streamer.pending_count(), 0);
    assert_eq!(events.len(), 2);

    let mut saw_ready = false;
    let mut saw_missing = false;
    for evt in events {
        match evt {
            AssetStreamEvent::ParticleEffectReady { effect_name, data } => {
                assert_eq!(effect_name, "building_damage");
                assert_eq!(data.bundle.root.to_ascii_lowercase(), "building_damage");
                assert!(data.bundle.systems.len() >= 2);
                saw_ready = true;
            }
            AssetStreamEvent::ParticleEffectMissing { effect_name } => {
                assert_eq!(effect_name, miss_key);
                saw_missing = true;
            }
            other => panic!("unexpected stream event: {other:?}"),
        }
    }
    assert!(saw_ready && saw_missing);

    // LRU eviction re-request symmetry via `forget_particle_effect`.
    streamer.forget_particle_effect("BUILDING_DAMAGE");
    assert!(streamer.request_particle_effect("building_damage"));
    assert!(!streamer.request_particle_effect("building_damage"));
    let re_events = drain_all_until(&mut streamer, Duration::from_secs(15));
    assert_eq!(re_events.len(), 1);
    assert!(matches!(
        &re_events[0],
        AssetStreamEvent::ParticleEffectReady { effect_name, .. } if effect_name == "building_damage"
    ));

    // `clear_cache_tracking` clears particle dedup keys too.
    streamer.clear_cache_tracking();
    assert!(streamer.request_particle_effect("building_damage"));
    assert!(streamer.request_particle_effect(miss_key));
    assert_eq!(streamer.pending_count(), 2);

    // Intentionally drop with queued/unread work to verify clean shutdown without deadlock.
    drop(streamer);
}
