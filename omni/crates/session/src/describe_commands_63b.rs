use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 6.3b world-finishing commands.
pub(crate) fn expected_command_shape_63b(cmd: &str) -> Option<&'static str> {
    match cmd {
        "build_3d_skybox_ring" => Some(
            r#"{"cmd":"build_3d_skybox_ring","config":{"sky_origin":[0,0,-4096],"ridge_scale":1.0,"ring_extent_factor":2.5,"include_abyss_cloud_sea":false,"include_skybox_fade":true,"include_skybox_trees":true,"fog_color":"185 204 226","ring_material":"omni_sky/skybox_forest_v1"}}"#,
        ),
        "apply_atmosphere_finish" => Some(
            r#"{"cmd":"apply_atmosphere_finish","config":{"min_exposure":0.78,"max_exposure":1.08,"bloom_scale":0.20,"tonemap_rate":0.25,"enable_env_sun":true,"sun_color":"255 244 214","sun_size":16,"sun_overlay_size":24,"shadow_color":"110 124 148","shadow_distance":96,"place_soundscapes":true,"outdoor_soundscape":"emp_alpine_wind","indoor_soundscape":"emp_bunker_interior","place_accent_lights":true,"accent_light_color":"255 214 162 180","sync_detail_vbsp":true,"detail_vbsp":"detail_omni.vbsp","detail_material":"omni_detail/detailsprites_v2"}}"#,
        ),
        "place_vis_helpers" => Some(
            r#"{"cmd":"place_vis_helpers","config":{"include_mountain_cores":true,"include_hint_plane":true,"include_visclusters":true,"viscluster_max_span_hu":8192.0,"viscluster_max_entities":16}}"#,
        ),
        "resize_map" => Some(r#"{"cmd":"resize_map","factor":0.8,"lift_hu":0}"#),
        "place_world_fx" => Some(
            r#"{"cmd":"place_world_fx","spec":{"kind":"weather","weather":"snow","name":"weather_main","density":65,"cell_size_hu":256.0,"sky_padding_hu":64.0}}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 6.3b world-finishing commands.
pub(crate) fn describe_command_63b(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "build_3d_skybox_ring" => Some((
            "Idempotently build a sealed 1:16-scale 3D-skybox outer ring, optional abyss cloud-sea sheets, chunked skyboxfade overlays, and sky_camera with exact undivided world fog distances.",
            vec![field(
                "config",
                "SkyboxRingConfig",
                true,
                "3D skybox ring origin, ridge scale, extent factor, cloud-sea/fade/tree flags, fog_color, and ring_material",
            )],
            json!({
                "cmd": "build_3d_skybox_ring",
                "config": {
                    "sky_origin": [0.0, 0.0, -4096.0],
                    "ridge_scale": 1.0,
                    "ring_extent_factor": 2.5,
                    "include_abyss_cloud_sea": false,
                    "include_skybox_fade": true,
                    "include_skybox_trees": true,
                    "fog_color": "185 204 226",
                    "ring_material": "omni_sky/skybox_forest_v1"
                }
            }),
        )),
        "apply_atmosphere_finish" => Some((
            "Upsert HDR tonemap + logic_auto, env_sun, shadow_control, safe env_fog_controller, undivided sky_camera sync, roof-aware soundscapes, unnamed 0-edict static accent lights, and detail.vbsp world properties.",
            vec![field(
                "config",
                "AtmosphereFinishConfig",
                true,
                "All fields required. outdoor_soundscape: mapire_snow|forest|night|desert|canyon|coast|swamp|industry|city|rain; indoor_soundscape: mapire_bunker|cave (all with mapire_ prefix), or own names from .omni_assets/game/scripts/soundscapes_<map>.txt",
            )],
            json!({
                "cmd": "apply_atmosphere_finish",
                "config": {
                    "min_exposure": 0.78,
                    "max_exposure": 1.08,
                    "bloom_scale": 0.20,
                    "tonemap_rate": 0.25,
                    "enable_env_sun": true,
                    "sun_color": "255 244 214",
                    "sun_size": 16,
                    "sun_overlay_size": 24,
                    "shadow_color": "110 124 148",
                    "shadow_distance": 96,
                    "place_soundscapes": true,
                    "outdoor_soundscape": "emp_alpine_wind",
                    "indoor_soundscape": "emp_bunker_interior",
                    "place_accent_lights": true,
                    "accent_light_color": "255 214 162 180",
                    "sync_detail_vbsp": true,
                    "detail_vbsp": "detail_omni.vbsp",
                    "detail_material": "omni_detail/detailsprites_v2"
                }
            }),
        )),
        "place_vis_helpers" => Some((
            "Idempotently replace buried TOOLS/TOOLSNODRAW mountain cores, horizontal TOOLSHINT/TOOLSSKIP sky plane, and upper-air func_viscluster brush entities.",
            vec![field(
                "config",
                "VisHelperConfig",
                true,
                "Mountain core, hint plane, and func_viscluster generation options",
            )],
            json!({
                "cmd": "place_vis_helpers",
                "config": {
                    "include_mountain_cores": true,
                    "include_hint_plane": true,
                    "include_visclusters": true,
                    "viscluster_max_span_hu": 8192.0,
                    "viscluster_max_entities": 16
                }
            }),
        )),
        "resize_map" => Some((
            "Make the whole map larger or smaller around the origin. Terrain, borders and roads stretch; buildings, props and bases keep their size and move along on the ground.",
            vec![
                field(
                    "factor",
                    "f64",
                    false,
                    "New size, 0.25 to 4 (0.8 = 80 percent); default 1",
                ),
                field(
                    "lift_hu",
                    "f64",
                    false,
                    "Raise (or lower) everything by this many HU; default 0",
                ),
            ],
            json!({ "cmd": "resize_map", "factor": 0.8 }),
        )),
        "place_world_fx" => Some((
            "Place a chained move_rope/keyframe_rope, func_tracktrain/path_track route (coexists with unique prefixes), or idempotently replace roof-aware func_precipitation weather.",
            vec![field(
                "spec",
                "WorldFxSpec",
                true,
                "Tagged {kind: \"rope_chain\"|\"tracktrain\"|\"weather\", ...}. weather: rain|snow|ash|snowfall; prefer snow (flakes keep up with runners), density 0-100",
            )],
            json!({
                "cmd": "place_world_fx",
                "spec": {
                    "kind": "rope_chain",
                    "name_prefix": "rope",
                    "points": [[0.0, 0.0, 128.0], [256.0, 0.0, 128.0]],
                    "slack": 128.0,
                    "width": 2.0,
                    "subdiv": 2,
                    "material": "cable/cable.vmt"
                }
            }),
        )),
        _ => None,
    }
}
