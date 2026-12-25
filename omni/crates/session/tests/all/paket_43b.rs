//! Integration tests for Paket 4.3b in `omni-session`:
//! background `AssetStreamer`, lazy `AudioVfxLibrary` queries, and `FgdHelper` exposure.

use std::time::{Duration, Instant};

use omni_session::{
    AssetStreamEvent, AssetStreamRequest, AssetStreamer, FgdHelper, MaterialCategory,
    ParticleEntry, PropCategory, Session, SoundCategory, SoundEntry, SoundscapeEntry,
};

fn sphere(property: &str) -> FgdHelper {
    FgdHelper::Sphere {
        property: property.to_owned(),
    }
}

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

fn wait_for_at_least_one(streamer: &mut AssetStreamer, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if streamer.pending_count() == 0 {
            break;
        }
        // Sleep briefly so the worker thread can finish decoding before testing drain_ready(1).
        std::thread::sleep(Duration::from_millis(10));
        if streamer.pending_count() > 0 {
            break;
        }
    }
}

#[test]
fn asset_streamer_dedups_decodes_drains_capped_and_drops_cleanly() {
    let req = AssetStreamRequest::Texture {
        material: "dev/dev_measurewall01a".to_owned(),
    };
    assert_eq!(req, req.clone());

    let mut streamer = AssetStreamer::new();
    assert_eq!(streamer.pending_count(), 0);
    assert!(streamer.drain_ready(4).is_empty());

    // Blank inputs are rejected without queuing or spawning work.
    assert!(!streamer.request_texture("   "));
    assert!(!streamer.request_model("", "models/foo.mdl", 0));
    assert!(!streamer.request_model("k", "   ", 0));
    assert!(!streamer.request_skybox("  "));
    assert_eq!(streamer.pending_count(), 0);

    // Enqueue missing assets and verify case/slash deduplication.
    let miss_tex = "nonexistent/omni_43b_missing_tex";
    let miss_mdl_key = "missing_model_key";
    let miss_mdl_path = "models/nonexistent/omni_43b_missing.mdl";
    let miss_sky = "omni_43b_missing_sky";
    assert!(streamer.request_texture(miss_tex));
    assert!(!streamer.request_texture("NONEXISTENT\\omni_43b_missing_tex"));
    assert!(streamer.request_model(miss_mdl_key, miss_mdl_path, 0));
    assert!(!streamer.request_model(miss_mdl_key, miss_mdl_path, 0));
    assert!(streamer.request_skybox(miss_sky));
    assert!(!streamer.request_skybox("OMNI_43B_MISSING_SKY"));
    assert_eq!(streamer.pending_count(), 3);

    // Also stream real Empires assets when installed to verify off-thread *Ready decoding.
    let session = Session::new_in_memory();
    let catalog = session.assets();
    let mut expected_tex = None;
    let mut expected_mdl = None;
    let mut expected_sky = None;
    if catalog.has_live_materials() {
        if let Some(mat) = catalog
            .search_brush_materials("concrete", MaterialCategory::Concrete, 1)
            .into_iter()
            .next()
            .or_else(|| {
                catalog
                    .search_brush_materials("", MaterialCategory::All, 1)
                    .into_iter()
                    .next()
            })
        {
            assert!(streamer.request_texture(&mat));
            assert!(!streamer.request_texture(&mat));
            expected_tex = Some(mat.replace('\\', "/").to_ascii_lowercase());
        }
        if let Some(sky) = catalog.list_skyboxes().first().cloned() {
            assert!(streamer.request_skybox(&sky));
            assert!(!streamer.request_skybox(&sky));
            expected_sky = Some(sky.to_ascii_lowercase());
        }
    }
    if catalog.has_live_models()
        && let Some(prop) = catalog
            .list_props("", PropCategory::All, false, 1)
            .into_iter()
            .next()
    {
        let key = format!("{}#{}", prop.model, prop.default_skin);
        assert!(streamer.request_model(&key, &prop.model, prop.default_skin));
        assert!(!streamer.request_model(&key, &prop.model, prop.default_skin));
        expected_mdl = Some(key);
    }

    let total_queued = 3
        + usize::from(expected_tex.is_some())
        + usize::from(expected_mdl.is_some())
        + usize::from(expected_sky.is_some());
    assert_eq!(streamer.pending_count(), total_queued);

    // Verify drain_ready(1) respects its cap and decrements pending_count accurately.
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut events = Vec::new();
    while events.is_empty() && Instant::now() < deadline {
        let one = streamer.drain_ready(1);
        assert!(one.len() <= 1);
        if one.is_empty() {
            wait_for_at_least_one(&mut streamer, Duration::from_millis(50));
        } else {
            assert_eq!(streamer.pending_count(), total_queued - 1);
            events.extend(one);
        }
    }
    assert_eq!(events.len(), 1, "expected first event before timeout");
    events.extend(drain_all_until(&mut streamer, Duration::from_secs(15)));
    assert_eq!(streamer.pending_count(), 0);
    assert_eq!(events.len(), total_queued);

    let mut saw_miss_tex = false;
    let mut saw_miss_mdl = false;
    let mut saw_miss_sky = false;
    let mut saw_ready_tex = false;
    let mut saw_ready_mdl = false;
    let mut saw_ready_sky = false;
    for evt in events {
        match evt {
            AssetStreamEvent::TextureMissing { key } if key == miss_tex => saw_miss_tex = true,
            AssetStreamEvent::ModelMissing { key } if key == miss_mdl_key => saw_miss_mdl = true,
            AssetStreamEvent::SkyboxMissing { skyname } if skyname == miss_sky => {
                saw_miss_sky = true
            }
            AssetStreamEvent::TextureReady { key, texture }
                if expected_tex.as_deref() == Some(key.as_str()) =>
            {
                assert!(texture.width > 0 && texture.height > 0);
                assert_eq!(
                    texture.rgba8.len(),
                    (texture.width * texture.height * 4) as usize
                );
                saw_ready_tex = true;
            }
            AssetStreamEvent::ModelReady {
                key,
                mesh,
                submesh_textures,
            } if expected_mdl.as_deref() == Some(key.as_str()) => {
                assert!(!mesh.submeshes.is_empty());
                for tex in &submesh_textures {
                    assert!(tex.width > 0 && tex.height > 0);
                }
                saw_ready_mdl = true;
            }
            AssetStreamEvent::SkyboxReady { skyname, skybox }
                if expected_sky.as_deref() == Some(skyname.as_str()) =>
            {
                assert!(skybox.face_size > 0);
                assert!(skybox.faces_rgba8.iter().all(|f| !f.is_empty()));
                saw_ready_sky = true;
            }
            other => panic!("unexpected stream event: {other:?}"),
        }
    }
    assert!(saw_miss_tex && saw_miss_mdl && saw_miss_sky);
    assert_eq!(saw_ready_tex, expected_tex.is_some());
    assert_eq!(saw_ready_mdl, expected_mdl.is_some());
    assert_eq!(saw_ready_sky, expected_sky.is_some());

    // Evicting cache tracking re-enables deduplicated keys.
    streamer.clear_cache_tracking();
    assert!(streamer.request_texture(miss_tex));
    assert!(streamer.request_model(miss_mdl_key, miss_mdl_path, 0));
    assert!(streamer.request_skybox(miss_sky));
    assert_eq!(streamer.pending_count(), 3);

    // Drop intentionally without draining pending/unread messages (must exit cleanly without deadlock).
    drop(streamer);
}

#[test]
fn session_audio_vfx_searches_return_authentic_entries() {
    let session = Session::new_in_memory();
    let (sounds, soundscapes, particles) = session.audio_vfx_counts();
    assert!(sounds > 0 && soundscapes > 0 && particles > 0);

    let live = session.audio_vfx_is_live();
    if live {
        assert!(
            sounds > 50,
            "expected full Empires sound index, got {sounds}"
        );
    }

    let building_sounds: Vec<SoundEntry> =
        session.search_sounds("refinery", Some(SoundCategory::Buildings), 10);
    assert!(!building_sounds.is_empty());
    assert!(building_sounds.iter().all(|s| {
        s.category == SoundCategory::Buildings && s.path.to_ascii_lowercase().contains("refinery")
    }));
    assert!(session.search_sounds("", None, 3).len() <= 3);

    let canyon_scapes: Vec<SoundscapeEntry> = session.search_soundscapes("canyon", 10);
    assert!(!canyon_scapes.is_empty());
    assert!(session.search_soundscapes("", 2).len() <= 2);

    let nuke_fx: Vec<ParticleEntry> = session.search_particles("nuke", 10);
    assert!(!nuke_fx.is_empty());
    assert!(session.search_particles("", 2).len() <= 2);
}

#[test]
fn session_fgd_class_exposes_expected_helpers() {
    let session = Session::new_in_memory();

    let light = session.fgd_class("light").expect("light");
    assert!(light.helpers.contains(&sphere("_fifty_percent_distance")));
    assert!(light.helpers.contains(&sphere("_zero_percent_distance")));

    let light_spot = session.fgd_class("light_spot").expect("light_spot");
    assert!(light_spot.helpers.contains(&FgdHelper::LightCone));
    assert!(
        light_spot
            .helpers
            .contains(&sphere("_fifty_percent_distance"))
    );
    assert!(
        light_spot
            .helpers
            .contains(&sphere("_zero_percent_distance"))
    );

    let light_dynamic = session.fgd_class("light_dynamic").expect("light_dynamic");
    assert!(light_dynamic.helpers.contains(&sphere("distance")));
    assert!(light_dynamic.helpers.contains(&FgdHelper::LightCone));

    let ambient = session
        .fgd_class("ambient_generic")
        .expect("ambient_generic");
    assert!(ambient.helpers.contains(&sphere("radius")));

    let soundscape = session.fgd_class("env_soundscape").expect("env_soundscape");
    assert!(soundscape.helpers.contains(&sphere("radius")));

    let cubemap = session.fgd_class("env_cubemap").expect("env_cubemap");
    assert!(cubemap.helpers.contains(&FgdHelper::SideList {
        property: "sides".to_owned(),
    }));

    let prop_static = session.fgd_class("prop_static").expect("prop_static");
    assert!(prop_static.helpers.contains(&sphere("fademindist")));
    assert!(prop_static.helpers.contains(&sphere("fademaxdist")));

    let door_rot = session
        .fgd_class("func_door_rotating")
        .expect("func_door_rotating");
    // Property-typed `origin(origin)` / `axis(axis)` fields automatically synthesize Origin/Axis
    // helpers even on real Empires `base.fgd` classes that omit class-header `origin()`/`axis()`.
    assert!(door_rot.helpers.contains(&FgdHelper::Origin {
        property: "origin".to_owned(),
    }));
    if door_rot
        .properties
        .iter()
        .any(|p| p.value_type.eq_ignore_ascii_case("axis"))
    {
        assert!(door_rot.helpers.contains(&FgdHelper::Axis {
            property: "axis".to_owned(),
        }));
    }
    if let Some(prop_door) = session.fgd_class("prop_door_rotating") {
        assert!(prop_door.helpers.contains(&FgdHelper::Axis {
            property: "axis".to_owned(),
        }));
    }
}

#[test]
fn asset_streamer_forget_model_allows_evicted_model_re_request() {
    let mut streamer = AssetStreamer::new();
    let key = "mdl:models/nonexistent/evicted_43b.mdl#0";
    assert!(streamer.request_model(key, "models/nonexistent/evicted_43b.mdl", 0));
    assert!(!streamer.request_model(key, "models/nonexistent/evicted_43b.mdl", 0));
    streamer.forget_model(key);
    assert!(streamer.request_model(key, "models/nonexistent/evicted_43b.mdl", 0));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while streamer.pending_count() > 0 && std::time::Instant::now() < deadline {
        let _ = streamer.drain_ready(8);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(streamer.pending_count(), 0);
}
