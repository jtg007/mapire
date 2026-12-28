use std::sync::Arc;

use omni_session::{
    CheckFocus, CompileLightingOptions, CustomCompileFlags, DescribeKind, DisplayModeOption,
    FindQuery, GameLaunchOptions, HeightmapOptions, LightingQualityPreset, LightmapQualityPreset,
    LookRequest, NativeCompileProfile, PlayRequest, PropIndirectMode,
};
use rmcp::model::{JsonObject, Tool};
use serde_json::{Value, json};

use crate::agent_steps::note_doing;
use crate::protocol::{FileOp, ToolRequest};

/// Returns the 8 lean MCP tool definitions for `omni` (`BAUPLAN.md` §§5, 11).
///
/// Total serialized `tools/list` JSON stays well under the 4,800-char (2,000-token) target
/// and 7,200-char (3,000-token) hard limit.
pub fn tool_definitions() -> Vec<Tool> {
    vec![
        Tool::new(
            "overview",
            "Map summary: bounds, counts, warnings, selection, history.",
            schema_obj(json!({
                "type": "object",
                "additionalProperties": false
            })),
        ),
        Tool::new(
            "find",
            "Search by name, class, keyvalue, material or connection (q) or near at; id = all details; or raycast, sample surface.",
            schema_obj(json!({
                "type": "object",
                "properties": {
                    "mode": { "type": "string", "enum": ["search", "raycast", "surface"] },
                    "id": { "type": "string" },
                    "q": { "type": "string" },
                    "kind": { "type": "string", "enum": ["block", "entity", "chalk"] },
                    "limit": { "type": "integer" },
                    "offset": { "type": "integer" },
                    "from": { "type": "array", "items": { "type": "number" } },
                    "dir": { "type": "array", "items": { "type": "number" } },
                    "to": { "type": "array", "items": { "type": "number" } },
                    "at": { "type": "array", "items": { "type": "number" }, "minItems": 2, "maxItems": 3 },
                    "max_dist": { "type": "number" },
                    "include_tools": { "type": "boolean" }
                },
                "additionalProperties": false
            })),
        ),
        Tool::new(
            "describe",
            "Docs for a command or class; file search by words (\"wood crate\"); name:\"all\" lists.",
            schema_obj(json!({
                "type": "object",
                "properties": {
                    "kind": { "type": "string", "enum": ["command", "entity", "texture", "model", "sound", "soundscape", "particle"] },
                    "name": { "type": "string" }
                },
                "required": ["kind", "name"],
                "additionalProperties": false
            })),
        ),
        Tool::new(
            "apply",
            "Atomic (1 undo; preview=ghost). Cmds: room,block,object,set,texture,move,\
             rename,delete,rotate,duplicate,extrude_face,clip_block,fit_texture,deform_block,flip,\
             tie_to_entity,move_to_world,hollow,stamp_opening,convex_merge,snap_vertices,align,\
             distribute,center_origins,arch_shape,polygon_block,build_recipe,face_edit,wrap_face_uv,\
             surface_op,batch_set,convert_dynamic_lights,set_connections,visgroup_op,set_cordon,\
             paste_special,chalk,undo,redo + terrain/water/Empires/finish cmds \
             (describe(command,\"all\")). \
             Ex:[{\"cmd\":\"room\",\"name\":\"r1\",\"origin\":[0,0,0],\"size\":[384,256,160]}]",
            schema_obj(json!({
                "type": "object",
                "properties": {
                    "commands": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": ["cmd"]
                        }
                    },
                    "preview": { "type": "boolean" },
                    "doing": { "type": "string" }
                },
                "required": ["commands"],
                "additionalProperties": false
            })),
        ),
        Tool::new(
            "file",
            "New, open, save; rescue maps (.bsp .gma .wad#MAP01 .grp .map); VMF or heightmap in/out (options: describe(command,\"import_heightmap\")).",
            schema_obj(json!({
                "type": "object",
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": ["new", "new_empires", "open", "save", "export_vmf", "import_vmf", "rescue", "export_heightmap", "import_heightmap"]
                    },
                    "path": { "type": "string" },
                    "starter": { "type": "string", "description": "new_empires: flat|highlands|alpine|canyon|coast|islands|mesa|fortress[:small|medium|large|huge][:noon|overcast|dusk|desert][:seed][:props=none|few|many]" },
                    "terrain": { "type": "object" }
                },
                "required": ["op"],
                "additionalProperties": false
            })),
        ),
        Tool::new(
            "play",
            "Compile & launch Empires; deploy:false keeps it out of the game folder.",
            schema_obj(json!({
                "type": "object",
                "properties": {
                    "profile": { "type": "string", "enum": ["vbsp_only", "fast", "final_ldr_hdr", "cordon_only"] },
                    "lighting_preset": { "type": "string" },
                    "lightmap_preset": { "type": "string" },
                    "ambient_occlusion": { "type": "boolean" },
                    "soft_sun_deg": { "type": "number" },
                    "prop_ambient": { "type": "boolean" },
                    "prop_indirect_mode": { "type": "string" },
                    "launch": { "type": "boolean" },
                    "deploy": { "type": "boolean" },
                    "vbsp_only": { "type": "boolean" },
                    "hotpatch_entities": { "type": "boolean" },
                    "auto_pak": { "type": "boolean" },
                    "vbsp_flags": { "type": "string" },
                    "vvis_flags": { "type": "string" },
                    "vrad_flags": { "type": "string" },
                    "display_mode": { "type": "string", "enum": ["steam_default", "windowed", "borderless", "fullscreen"] },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "extra_launch_args": { "type": "string" },
                    "prefer_steam": { "type": "boolean" }
                },
                "additionalProperties": false
            })),
        ),
        Tool::new(
            "look",
            "Capture an image of the current map.",
            schema_obj(json!({
                "type": "object",
                "properties": {
                    "view": { "type": "string", "enum": ["perspective", "top", "front", "side", "quad", "contact_sheet"] },
                    "from": { "type": "array", "items": { "type": "number" } },
                    "at": { "type": "array", "items": { "type": "number" }, "minItems": 3 },
                    "width": { "type": "integer" },
                    "height": { "type": "integer" },
                    "out_path": { "type": "string" },
                    "show_chalk": { "type": "boolean" }
                },
                "additionalProperties": false
            })),
        ),
        Tool::new(
            "check",
            "Audit rules, terrain, tactics, economy, I/O sim, or BSP rescue.",
            schema_obj(json!({
                "type": "object",
                "properties": {
                    "focus": { "type": "string", "enum": ["rules", "terrain", "tactics", "economy", "io", "rescue", "optimization", "all"] },
                    "target_players": { "type": "integer" },
                    "structural_grid_hu": { "type": "integer", "enum": [0, 16, 32, 64] },
                    "auto_fix": { "type": "boolean" },
                    "sim_target": { "type": "string" },
                    "sim_output": { "type": "string" },
                    "sim_players": { "type": "integer", "enum": [14, 32, 64] },
                    "sim_max_time_s": { "type": "number", "minimum": 0.0 }
                },
                "additionalProperties": false
            })),
        ),
    ]
}

fn schema_obj(value: Value) -> Arc<JsonObject> {
    match value {
        Value::Object(map) => Arc::new(map),
        _ => Arc::new(JsonObject::new()),
    }
}

/// Converts raw MCP `tools/call` arguments into a strongly typed `ToolRequest`.
pub fn parse_tool_call(name: &str, args: Option<JsonObject>) -> Result<ToolRequest, String> {
    let args_val = Value::Object(args.unwrap_or_default());

    match name {
        "overview" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct EmptyArgs {}
            let _: EmptyArgs = serde_json::from_value(args_val)
                .map_err(|e| format!("invalid `overview` arguments: {e}. Expected: {{}}"))?;
            Ok(ToolRequest::Overview)
        }
        "find" => {
            let query: FindQuery = serde_json::from_value(args_val).map_err(|e| {
                format!(
                    "invalid `find` arguments: {e}. Expected: {{\"mode\":\"search|raycast|surface\",\"kind\":\"block|entity|chalk\",\"q\":\"...\",\"id\":\"...\",\"limit\":20,\"from\":[0,0,0],\"dir\":[1,0,0],\"to\":[64,0,0],\"at\":[0,0],\"max_dist\":1024,\"include_tools\":false}}"
                )
            })?;
            Ok(ToolRequest::Find { query })
        }
        "describe" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct DescribeArgs {
                kind: DescribeKind,
                name: String,
            }
            let parsed: DescribeArgs = serde_json::from_value(args_val).map_err(|e| {
                format!(
                    "invalid `describe` arguments: {e}. Expected: {{\"kind\":\"command|entity|texture|model|sound|soundscape|particle\",\"name\":\"...\"}}"
                )
            })?;
            Ok(ToolRequest::Describe {
                kind: parsed.kind,
                name: parsed.name,
            })
        }
        "apply" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct ApplyArgs {
                commands: Value,
                #[serde(default)]
                preview: bool,
                #[serde(default)]
                doing: Option<String>,
            }
            let mut parsed: ApplyArgs = serde_json::from_value(args_val).map_err(|e| {
                format!(
                    "invalid `apply` arguments: {e}. Expected: {{\"commands\":[{{\"cmd\":\"room\",\"name\":\"r1\",\"origin\":[0,0,0],\"size\":[384,256,160]}}],\"preview\":false}}"
                )
            })?;
            if parsed.commands.as_array().is_some_and(Vec::is_empty) {
                return Err(
                    "`commands` array must contain at least one command. Expected: {\"commands\":[{\"cmd\":\"room\",\"name\":\"r1\",\"origin\":[0,0,0],\"size\":[384,256,160]}]}"
                        .to_owned(),
                );
            }
            if let Some(doing) = parsed.doing {
                note_doing(&mut parsed.commands, &doing);
            }
            if parsed.preview {
                Ok(ToolRequest::ApplyPreview {
                    commands: parsed.commands,
                })
            } else {
                Ok(ToolRequest::Apply {
                    commands: parsed.commands,
                })
            }
        }
        "file" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct FileArgs {
                op: FileOp,
                #[serde(default)]
                path: Option<String>,
                #[serde(default)]
                starter: Option<String>,
                #[serde(default)]
                terrain: Option<HeightmapOptions>,
            }
            let parsed: FileArgs = serde_json::from_value(args_val).map_err(|e| {
                format!(
                    "invalid `file` arguments: {e}. Expected: {{\"op\":\"new|new_empires|open|save|export_vmf|import_vmf|rescue|export_heightmap|import_heightmap\",\"path\":\"...\"}}"
                )
            })?;
            Ok(ToolRequest::File {
                op: parsed.op,
                path: parsed.path,
                starter: parsed.starter,
                terrain: parsed.terrain,
            })
        }
        "play" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct PlayArgs {
                #[serde(default)]
                profile: Option<NativeCompileProfile>,
                #[serde(default)]
                lighting_preset: Option<LightingQualityPreset>,
                #[serde(default)]
                lightmap_preset: LightmapQualityPreset,
                #[serde(default)]
                ambient_occlusion: Option<bool>,
                #[serde(default)]
                soft_sun_deg: Option<f32>,
                #[serde(default)]
                prop_ambient: Option<bool>,
                #[serde(default)]
                prop_indirect_mode: Option<PropIndirectMode>,
                #[serde(default)]
                launch: bool,
                #[serde(default = "default_true_arg")]
                deploy: bool,
                #[serde(default)]
                vbsp_only: bool,
                #[serde(default)]
                hotpatch_entities: bool,
                #[serde(default = "default_true_arg")]
                auto_pak: bool,
                #[serde(default)]
                vbsp_flags: String,
                #[serde(default)]
                vvis_flags: String,
                #[serde(default)]
                vrad_flags: String,
                #[serde(default)]
                display_mode: DisplayModeOption,
                #[serde(default)]
                width: Option<u32>,
                #[serde(default)]
                height: Option<u32>,
                #[serde(default)]
                extra_launch_args: String,
                #[serde(default = "default_true_arg")]
                prefer_steam: bool,
            }
            fn default_true_arg() -> bool {
                true
            }
            let parsed: PlayArgs = serde_json::from_value(args_val).map_err(|e| {
                format!(
                    "invalid `play` arguments: {e}. Expected: {{\"profile\":\"vbsp_only|fast|final_ldr_hdr|cordon_only\",\"launch\":false}}"
                )
            })?;
            let request = PlayRequest {
                profile: parsed.profile,
                lighting: CompileLightingOptions {
                    preset: parsed.lighting_preset,
                    lightmap_preset: parsed.lightmap_preset,
                    ambient_occlusion: parsed.ambient_occlusion,
                    soft_sun_deg: parsed.soft_sun_deg,
                    prop_ambient: parsed.prop_ambient,
                    prop_indirect_mode: parsed.prop_indirect_mode,
                    ..CompileLightingOptions::default()
                },
                vbsp_only: parsed.vbsp_only,
                hotpatch_entities: parsed.hotpatch_entities,
                cordon_only: parsed.profile == Some(NativeCompileProfile::CordonOnly),
                cordon_bounds: None,
                custom_flags: CustomCompileFlags {
                    vbsp: parsed.vbsp_flags,
                    vvis: parsed.vvis_flags,
                    vrad: parsed.vrad_flags,
                },
                auto_pak: parsed.auto_pak,
                keep_projected_ground: false,
                deploy: parsed.deploy,
                launch: parsed.launch,
                launch_options: GameLaunchOptions {
                    display_mode: parsed.display_mode,
                    width: parsed.width,
                    height: parsed.height,
                    extra_args: parsed.extra_launch_args,
                    prefer_steam: parsed.prefer_steam,
                },
                game_dir: None,
                compiler_dir: None,
            };
            Ok(ToolRequest::Play { request })
        }
        "look" => {
            let request: LookRequest = serde_json::from_value(args_val).map_err(|e| {
                format!(
                    "invalid `look` arguments: {e}. Expected: {{\"view\":\"perspective|top|front|side|quad|contact_sheet\",\"show_chalk\":true,\"out_path\":\"...\"}}"
                )
            })?;
            let view_norm = request.view.trim().to_ascii_lowercase();
            if !matches!(
                view_norm.as_str(),
                "perspective" | "top" | "front" | "side" | "quad" | "contact_sheet"
            ) {
                return Err(format!(
                    "invalid `look.view` `{}`: expected one of perspective, top, front, side, quad, contact_sheet",
                    request.view
                ));
            }
            Ok(ToolRequest::Look { request })
        }
        "check" => {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct CheckArgs {
                #[serde(default)]
                focus: CheckFocus,
                #[serde(default)]
                target_players: Option<u32>,
                #[serde(default)]
                structural_grid_hu: Option<u32>,
                #[serde(default)]
                auto_fix: bool,
                #[serde(default)]
                sim_target: Option<String>,
                #[serde(default)]
                sim_output: Option<String>,
                #[serde(default)]
                sim_players: Option<u32>,
                #[serde(default)]
                sim_max_time_s: Option<f64>,
            }
            let parsed: CheckArgs = serde_json::from_value(args_val).map_err(|e| {
                format!(
                    "invalid `check` arguments: {e}. Expected: {{\"focus\":\"rules|terrain|tactics|economy|io|rescue|all\",\"target_players\":64}}"
                )
            })?;
            Ok(ToolRequest::Check {
                focus: parsed.focus,
                target_players: parsed.target_players,
                structural_grid_hu: parsed.structural_grid_hu,
                auto_fix: parsed.auto_fix,
                sim_target: parsed.sim_target,
                sim_output: parsed.sim_output,
                sim_players: parsed.sim_players,
                sim_max_time_s: parsed.sim_max_time_s,
            })
        }
        other => Err(format!(
            "unknown tool `{other}` (available tools: overview, find, describe, apply, file, play, look, check)"
        )),
    }
}
