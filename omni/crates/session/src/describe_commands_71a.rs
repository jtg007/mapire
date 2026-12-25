use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Phase 7 Paket 7.1a `.mprefab` commands.
pub(crate) fn expected_command_shape_71a(cmd: &str) -> Option<&'static str> {
    match cmd {
        "place_mprefab" => Some(
            r#"{"cmd":"place_mprefab","manifest":{...},"source_sha256":"","origin":[0,0,0],"yaw_deg":0,"scale":1,"emit_vis_blockers":true,"emit_zones":true,"bundle_path_hint":""}"#,
        ),
        "replace_blockout_with_mprefab" => Some(
            r#"{"cmd":"replace_blockout_with_mprefab","block_ids":["b-1"],"manifest":{...},"source_sha256":"","mode":"worldspawn_vis_nodraw","inset_hu":16,"yaw_deg":0,"scale":1,"emit_zones":true,"bundle_path_hint":"","anchor_override":null}"#,
        ),
        "hot_reload_mprefab" => Some(
            r#"{"cmd":"hot_reload_mprefab","manifest":{...},"new_source_sha256":"","bundle_path_hint":"","sync_vis_and_zones":true}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Phase 7 Paket 7.1a `.mprefab` commands.
pub(crate) fn describe_command_71a(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "place_mprefab" => Some((
            "Place a Schema v1 .mprefab prop_static with deterministic mp_NNN instance ID, inscribed 16-HU TOOLS/TOOLSNODRAW VIS blockers, and mapped zone brush entities in one undo step.",
            vec![
                field(
                    "manifest",
                    "MprefabManifest",
                    true,
                    "Validated Schema v1 manifest.json",
                ),
                field(
                    "source_sha256",
                    "string",
                    false,
                    "Bundle digest for stale Hot-Reload detection",
                ),
                field("origin", "[f64;3]", true, "World placement origin in HU"),
                field(
                    "yaw_deg",
                    "f64",
                    false,
                    "Z yaw rotation degrees (default 0)",
                ),
                field("scale", "f64", false, "Uniform modelscale > 0 (default 1)"),
                field(
                    "emit_vis_blockers",
                    "bool",
                    false,
                    "Emit inscribed 16-HU VIS blockers (default true)",
                ),
                field(
                    "emit_zones",
                    "bool",
                    false,
                    "Emit mapped Empires/clip/nav zones (default true)",
                ),
                field(
                    "bundle_path_hint",
                    "string",
                    false,
                    "Optional bundle path hint for Hot-Reload",
                ),
            ],
            json!({
                "cmd": "place_mprefab",
                "manifest": {
                    "schema_version": 1,
                    "asset_id": "arch_bunker_01",
                    "bounds_hu": {"min": [-128.0, -64.0, 0.0], "max": [128.0, 64.0, 128.0]},
                    "model_path": "models/mapire_custom/arch_bunker_01/arch_bunker_01.mdl"
                },
                "source_sha256": "",
                "origin": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
                "scale": 1.0,
                "emit_vis_blockers": true,
                "emit_zones": true,
                "bundle_path_hint": ""
            }),
        )),
        "replace_blockout_with_mprefab" => Some((
            "Atomically replace worldspawn or brush-entity blockout solids with an .mprefab prop_static plus opening-preserving 16-HU worldspawn nodraw VIS sealers or a func_detail playerclip core.",
            vec![
                field(
                    "block_ids",
                    "array<string>",
                    true,
                    "Worldspawn or brush-entity block IDs to replace",
                ),
                field(
                    "manifest",
                    "MprefabManifest",
                    true,
                    "Validated Schema v1 manifest.json",
                ),
                field(
                    "source_sha256",
                    "string",
                    false,
                    "Bundle digest for Hot-Reload tracking",
                ),
                field(
                    "mode",
                    "BlockoutSealerMode",
                    false,
                    "worldspawn_vis_nodraw | playerclip_core | remove_blockout",
                ),
                field(
                    "inset_hu",
                    "f64",
                    false,
                    "Inward sealer inset in HU (default 16)",
                ),
                field(
                    "yaw_deg",
                    "f64",
                    false,
                    "Z yaw rotation degrees (default 0)",
                ),
                field("scale", "f64", false, "Uniform modelscale > 0 (default 1)"),
                field(
                    "emit_zones",
                    "bool",
                    false,
                    "Emit manifest zone brush entities (default true)",
                ),
                field(
                    "bundle_path_hint",
                    "string",
                    false,
                    "Optional bundle path hint",
                ),
                field(
                    "anchor_override",
                    "[f64;3]?",
                    false,
                    "Optional override for computed floor-center anchor",
                ),
            ],
            json!({
                "cmd": "replace_blockout_with_mprefab",
                "block_ids": ["b-001", "b-002"],
                "manifest": {
                    "schema_version": 1,
                    "asset_id": "be_portal_01",
                    "bounds_hu": {"min": [-192.0, -64.0, 0.0], "max": [192.0, 64.0, 256.0]},
                    "model_path": "models/mapire_custom/be_portal_01/be_portal_01.mdl"
                },
                "mode": "worldspawn_vis_nodraw",
                "inset_hu": 16.0,
                "yaw_deg": 0.0,
                "scale": 1.0,
                "emit_zones": true,
                "bundle_path_hint": ""
            }),
        )),
        "hot_reload_mprefab" => Some((
            "Refresh every placed instance of manifest.asset_id (model, solid, sha256, path, VRAD foliage flags, and manifest vis_blocker/zone entities) while preserving blockout VIS sealers.",
            vec![
                field(
                    "manifest",
                    "MprefabManifest",
                    true,
                    "Updated Schema v1 manifest.json",
                ),
                field(
                    "new_source_sha256",
                    "string",
                    false,
                    "Updated bundle digest",
                ),
                field(
                    "bundle_path_hint",
                    "string",
                    false,
                    "Optional updated bundle path",
                ),
                field(
                    "sync_vis_and_zones",
                    "bool",
                    false,
                    "Refresh manifest vis_blocker & zone entities (default true)",
                ),
            ],
            json!({
                "cmd": "hot_reload_mprefab",
                "manifest": {
                    "schema_version": 1,
                    "asset_id": "arch_bunker_01",
                    "bounds_hu": {"min": [-128.0, -64.0, 0.0], "max": [128.0, 64.0, 128.0]},
                    "model_path": "models/mapire_custom/arch_bunker_01/arch_bunker_01.mdl"
                },
                "new_source_sha256": "abc123",
                "bundle_path_hint": "",
                "sync_vis_and_zones": true
            }),
        )),
        _ => None,
    }
}
