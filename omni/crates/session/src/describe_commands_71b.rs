use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Phase 7 Paket 7.1b Propper++ & True-Scale commands.
pub(crate) fn expected_command_shape_71b(cmd: &str) -> Option<&'static str> {
    match cmd {
        "bake_brushes_to_prop" => Some(
            r#"{"cmd":"bake_brushes_to_prop","block_ids":["b-1"],"prop_id":"arch_a1b2c3","model_path":"models/omni_propper/arch_a1b2c3/arch_a1b2c3.mdl","anchor_hu":[0,0,0],"solid":true,"source_sha256":""}"#,
        ),
        "unbake_prop_to_brushes" => {
            Some(r#"{"cmd":"unbake_prop_to_brushes","entity_id":"propper_001","backup":{...}}"#)
        }
        "apply_scaled_prop_bake" => Some(
            r#"{"cmd":"apply_scaled_prop_bake","entity_ids":["e-1"],"source_model":"models/props/foo.mdl","baked_model":"models/mapire_scaled/sp_foo_s135_0123456789.mdl","scale":1.35,"cache_key":"","is_foliage":false,"has_phy":true}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Phase 7 Paket 7.1b Propper++ & True-Scale commands.
pub(crate) fn describe_command_71b(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "bake_brushes_to_prop" => Some((
            "Atomically replace worldspawn or brush-entity solids with a compiled Propper++ 0-edict prop_static (`propper_NNN`) carrying `_omni_propper_*` restoration metadata in one undo step.",
            vec![
                field(
                    "block_ids",
                    "array<string>",
                    true,
                    "Worldspawn or brush-entity block IDs replaced by the baked prop",
                ),
                field(
                    "prop_id",
                    "string",
                    true,
                    "Validated <= 18-char Propper++ asset ID",
                ),
                field(
                    "model_path",
                    "string",
                    true,
                    "POSIX lowercase .mdl path <= 63 bytes under models/omni_propper/",
                ),
                field(
                    "anchor_hu",
                    "[f64;3]",
                    true,
                    "Floor-center world origin in HU matching the source backup",
                ),
                field(
                    "solid",
                    "bool",
                    false,
                    "Set solid=6 when .phy hulls were compiled, else 0 (default true)",
                ),
                field(
                    "source_sha256",
                    "string",
                    false,
                    "Source brush geometry digest stored in _omni_propper_sha256",
                ),
            ],
            json!({
                "cmd": "bake_brushes_to_prop",
                "block_ids": ["b-001", "b-002"],
                "prop_id": "arch_a1b2c3",
                "model_path": "models/omni_propper/arch_a1b2c3/arch_a1b2c3.mdl",
                "anchor_hu": [0.0, 0.0, 0.0],
                "solid": true,
                "source_sha256": ""
            }),
        )),
        "unbake_prop_to_brushes" => Some((
            "Restore editable worldspawn Block solids from a PropperSourceBackup transformed to the target prop_static's current origin and angles, removing the prop_static in one undo step.",
            vec![
                field(
                    "entity_id",
                    "string",
                    true,
                    "Target Propper++ prop_static entity ID",
                ),
                field(
                    "backup",
                    "PropperSourceBackup",
                    true,
                    "Anchor-local source brush backup loaded from propper/<prop_id>.blocks.json",
                ),
            ],
            json!({
                "cmd": "unbake_prop_to_brushes",
                "entity_id": "propper_001",
                "backup": {
                    "schema_version": 1,
                    "prop_id": "arch_a1b2c3",
                    "model_path": "models/omni_propper/arch_a1b2c3/arch_a1b2c3.mdl",
                    "surfaceprop": "concrete",
                    "collision_mode": "per_brush_convex_hulls",
                    "anchor_hu": [0.0, 0.0, 0.0],
                    "blocks_local": []
                }
            }),
        )),
        "apply_scaled_prop_bake" => Some((
            "Apply a True-Scale compiled .mdl+.phy variant (or restore the canonical 1.00 model) across one or more prop_static entities, removing modelscale/uniformscale so Source never double-scales.",
            vec![
                field(
                    "entity_ids",
                    "array<string>",
                    true,
                    "Target prop_static entity IDs",
                ),
                field(
                    "source_model",
                    "string",
                    true,
                    "Canonical 1:1 source .mdl path (preserved across repeated re-scales)",
                ),
                field(
                    "baked_model",
                    "string",
                    true,
                    "Baked models/mapire_scaled/*.mdl path <= 63 bytes (ignored when scale == 1.00)",
                ),
                field(
                    "scale",
                    "f64",
                    true,
                    "Uniform scale in [0.25, 4.00] quantized to the 0.05 grid",
                ),
                field(
                    "cache_key",
                    "string",
                    false,
                    "SHA-256 disk-cache key stored in _omni_scale_cache_key",
                ),
                field(
                    "is_foliage",
                    "bool",
                    false,
                    "Ensure disableselfshadowing=1 and ignorenormals=1 (default false)",
                ),
                field(
                    "has_phy",
                    "bool",
                    false,
                    "Set solid=6 when .phy exists, else solid=0 (default true)",
                ),
            ],
            json!({
                "cmd": "apply_scaled_prop_bake",
                "entity_ids": ["e-001", "e-002"],
                "source_model": "models/props/foo.mdl",
                "baked_model": "models/mapire_scaled/sp_foo_s135_0123456789.mdl",
                "scale": 1.35,
                "cache_key": "0123456789abcdef",
                "is_foliage": false,
                "has_phy": true
            }),
        )),
        _ => None,
    }
}
