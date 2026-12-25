use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 5.3 road, prop, and water commands.
pub(crate) fn expected_command_shape_5b(cmd: &str) -> Option<&'static str> {
    match cmd {
        "grade_road_spline" => Some(
            r#"{"cmd":"grade_road_spline","spec":{"control_points":[[0,0],[512,0]],"width_hu":384,"shoulder_hu":192,"max_grade_deg":24,"paint_road_alpha":true,"emit_road_overlays":true,"overlay_material":null,"emit_cliff_overlays":false,"cliff_overlay_material":null}}"#,
        ),
        "spray_props" => Some(
            r#"{"cmd":"spray_props","spec":{"center":[0,0],"radius_hu":512,"spacing_hu":192,"seed":53,"biome":"alpine","custom_model":null,"custom_skin":0,"align_to_normal":true,"max_slope_deg":36,"min_z":null,"max_z":null,"max_props":64}}"#,
        ),
        "apply_batch_prop_fades" => Some(
            r#"{"cmd":"apply_batch_prop_fades","targets":[],"snap_to_terrain":true,"align_to_normal":false,"apply_four_tier_fades":true}"#,
        ),
        "dress_base_area" => Some(r#"{"cmd":"dress_base_area","center_xy":null,"seed":42}"#),
        "create_water_volume" => Some(
            r#"{"cmd":"create_water_volume","spec":{"name":"lake","min_xy":[0,0],"max_xy":[512,512],"water_z":64,"bottom_z":-64,"water_material":"NATURE/WATER_CANALS03","blend_shoreline_alpha":true,"emit_shoreline_overlays":true,"bind_cubemaps":true}}"#,
        ),
        "bind_water_cubemaps" => Some(r#"{"cmd":"bind_water_cubemaps"}"#),
        "place_empires_template" => Some(
            r#"{"cmd":"place_empires_template","classname":"emp_building_imp_vehiclefactory","origin":[0,0,0],"yaw_deg":0,"with_mine_restrict":true}"#,
        ),
        "restrict_buildable_roofs" => {
            Some(r#"{"cmd":"restrict_buildable_roofs","block_ids":[],"height_hu":192}"#)
        }
        "sync_biome_camo_skin" => Some(r#"{"cmd":"sync_biome_camo_skin","skin":2}"#),
        "place_zone" => Some(
            r#"{"cmd":"place_zone","kind":"eng_restrict","points_xy":[[0,0],[256,256]],"z_min":0,"z_max":128,"team":"all","damage":20,"nav_tags":""}"#,
        ),
        "apply_symmetry" => Some(
            r#"{"cmd":"apply_symmetry","mode":"point180","source_side":"auto","center_xy":[0,0],"swap_faction":true,"repair_existing":true}"#,
        ),
        "swap_selection_be_nf" => {
            Some(r#"{"cmd":"swap_selection_be_nf","target_ids":["e-xxxxx"]}"#)
        }
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 5.3/6.1b/6.2 commands.
pub(crate) fn describe_command_5b(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "grade_road_spline" => Some((
            "Grade a cross-slope-free <=28 deg tank track bench along a 2D spline on displacements, paint road alpha, stitch seams, and emit road/cliff info_overlays.",
            vec![field(
                "spec",
                "RoadBenchSpec",
                true,
                "{control_points:[[x,y],...](>=2), width_hu:384, shoulder_hu:192, max_grade_deg:24, paint_road_alpha:true, emit_road_overlays:true, overlay_material:null, emit_cliff_overlays:false, cliff_overlay_material:null}",
            )],
            json!({
                "cmd": "grade_road_spline",
                "spec": {
                    "control_points": [[0.0, 0.0], [512.0, 0.0]],
                    "width_hu": 384.0,
                    "shoulder_hu": 192.0,
                    "max_grade_deg": 24.0,
                    "paint_road_alpha": true,
                    "emit_road_overlays": true,
                    "overlay_material": null,
                    "emit_cliff_overlays": false,
                    "cliff_overlay_material": null
                }
            }),
        )),
        "spray_props" => Some((
            "Deterministically spray Poisson-disc prop_static entities onto displacements, avoiding water and banned models, with 4-tier fades and foliage VRAD flags.",
            vec![field(
                "spec",
                "PropSpraySpec",
                true,
                "{center:[x,y], radius_hu:512, spacing_hu:192, seed:53, biome:\"alpine\"|\"canyon\"|\"coast\"|\"islands\"|\"mesa\"|\"mountain_fortress\", custom_model:null, custom_skin:0, align_to_normal:true, max_slope_deg:36, min_z:null, max_z:null, max_props:64}",
            )],
            json!({
                "cmd": "spray_props",
                "spec": {
                    "center": [0.0, 0.0],
                    "radius_hu": 512.0,
                    "spacing_hu": 192.0,
                    "seed": 53,
                    "biome": "alpine",
                    "custom_model": null,
                    "custom_skin": 0,
                    "align_to_normal": true,
                    "max_slope_deg": 36.0,
                    "min_z": null,
                    "max_z": null,
                    "max_props": 64
                }
            }),
        )),
        "apply_batch_prop_fades" => Some((
            "Smart-snap targeted (or all) prop_static entities onto terrain and apply monotonic 4-tier fade distances and foliage VRAD flags.",
            vec![
                field(
                    "targets",
                    "array<string>",
                    false,
                    "Entity IDs/names (default [] = all prop_static)",
                ),
                field(
                    "snap_to_terrain",
                    "bool",
                    false,
                    "Snap prop origins onto displacement surface (default true)",
                ),
                field(
                    "align_to_normal",
                    "bool",
                    false,
                    "Align non-foliage pitch/roll to terrain normal (default false)",
                ),
                field(
                    "apply_four_tier_fades",
                    "bool",
                    false,
                    "Apply monotonic 4-tier fade distances and foliage VRAD flags (default true)",
                ),
            ],
            json!({
                "cmd": "apply_batch_prop_fades",
                "targets": [],
                "snap_to_terrain": true,
                "align_to_normal": false,
                "apply_four_tier_fades": true
            }),
        )),
        "dress_base_area" => Some((
            "Place terrain-snapped Empires tactical base dressing props around commander/building origins (or center_xy) with cardinal driveway clearances.",
            vec![
                field(
                    "center_xy",
                    "[f64;2]|null",
                    false,
                    "Fallback base center when no commander/building exists (default null)",
                ),
                field("seed", "u64", false, "Deterministic PRNG seed (default 42)"),
            ],
            json!({
                "cmd": "dress_base_area",
                "center_xy": null,
                "seed": 42
            }),
        )),
        "create_water_volume" => Some((
            "Create a Source water brush (+Z water face, 5 TOOLS/TOOLSNODRAW faces), blend shoreline alpha, emit water_lod_control, bind env_cubemap sides, and emit shoreline overlays.",
            vec![field(
                "spec",
                "WaterVolumeSpec",
                true,
                "{name:\"lake\"|null, min_xy:[x0,y0], max_xy:[x1,y1], water_z:64, bottom_z:-64, water_material:\"NATURE/WATER_CANALS03\", blend_shoreline_alpha:true, emit_shoreline_overlays:true, bind_cubemaps:true}",
            )],
            json!({
                "cmd": "create_water_volume",
                "spec": {
                    "name": "lake",
                    "min_xy": [0.0, 0.0],
                    "max_xy": [512.0, 512.0],
                    "water_z": 64.0,
                    "bottom_z": -64.0,
                    "water_material": "NATURE/WATER_CANALS03",
                    "blend_shoreline_alpha": true,
                    "emit_shoreline_overlays": true,
                    "bind_cubemaps": true
                }
            }),
        )),
        "bind_water_cubemaps" => Some((
            "Assign missing vmf_side_id values and bind every +Z water face to an env_cubemap `sides` property in one undo step.",
            Vec::new(),
            json!({
                "cmd": "bind_water_cubemaps"
            }),
        )),
        "place_empires_template" => Some((
            "Place any of the 57 Empires 2.39 emp_* PointClass or SolidClass templates with FGD defaults; vehicle factories optionally include a snapped emp_mine_restrict exit lane.",
            vec![
                field(
                    "classname",
                    "string",
                    true,
                    "Empires 2.39 emp_* template classname",
                ),
                field(
                    "origin",
                    "PositionSpec",
                    true,
                    "World position [x,y,z] or anchor",
                ),
                field(
                    "yaw_deg",
                    "f64",
                    false,
                    "Facing yaw in degrees (default 0.0)",
                ),
                field(
                    "with_mine_restrict",
                    "bool",
                    false,
                    "Auto-place VF exit emp_mine_restrict (default true)",
                ),
            ],
            json!({
                "cmd": "place_empires_template",
                "classname": "emp_building_imp_vehiclefactory",
                "origin": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
                "with_mine_restrict": true
            }),
        )),
        "restrict_buildable_roofs" => Some((
            "Wrap unrestricted buildable roofs (or explicit block_ids) in 16-HU-snapped emp_comm_restrict brushes to block commander roof exploits.",
            vec![
                field(
                    "block_ids",
                    "array<string>",
                    false,
                    "Target block IDs (default [] = auto-detect)",
                ),
                field(
                    "height_hu",
                    "f64",
                    false,
                    "Restrict brush height in HU >= 32 (default 192.0)",
                ),
            ],
            json!({
                "cmd": "restrict_buildable_roofs",
                "block_ids": [],
                "height_hu": 192.0
            }),
        )),
        "sync_biome_camo_skin" => Some((
            "Update `Skin` (0..=6) on every emp_info_params entity, or create one with FGD defaults at [0, 0, 128].",
            vec![field("skin", "u8", true, "Empires camo skin index (0..=6)")],
            json!({"cmd": "sync_biome_camo_skin", "skin": 2}),
        )),
        "place_zone" => Some((
            "Place any of the 13 verified clip, Empires restriction/zone, or Bot nav volumes from 2 box corners or >=3 XY polygon vertices.",
            vec![
                field(
                    "kind",
                    "MapZoneKind",
                    true,
                    "clip_all|player_clip|block_bullets|comm_restrict|eng_restrict|mine_restrict|infantry_restrict|trigger_hurt|vehicle_repair|vehicle_spawn|nav_avoid|nav_prefer|nav_blocker",
                ),
                field(
                    "points_xy",
                    "array<[f64;2]>",
                    true,
                    "2 box corners [min,max] or >=3 polygon vertices",
                ),
                field("z_min", "f64", true, "Bottom Z in HU"),
                field("z_max", "f64", true, "Top Z in HU (min height 16)"),
                field("team", "MapZoneTeam", false, "all|be|nf (default all)"),
                field("damage", "u32", false, "trigger_hurt damage (default 20)"),
                field(
                    "nav_tags",
                    "string",
                    false,
                    "Nav volume tags (default empty)",
                ),
            ],
            json!({"cmd":"place_zone","kind":"eng_restrict","points_xy":[[0.0,0.0],[256.0,256.0]],"z_min":0.0,"z_max":128.0,"team":"all","damage":20,"nav_tags":""}),
        )),
        "apply_symmetry" => Some((
            "Mirror or rotate the active half of the map across center_xy, optionally repairing destination geometry and swapping BE/NF factions and local I/O.",
            vec![
                field(
                    "mode",
                    "SymmetryMode",
                    true,
                    "point180|mirror_x|mirror_y|quad_xy",
                ),
                field(
                    "source_side",
                    "SymmetrySourceSide",
                    false,
                    "auto|neg_x|pos_x|neg_y|pos_y (default auto)",
                ),
                field(
                    "center_xy",
                    "[f64;2]",
                    false,
                    "Symmetry pivot XY (default [0,0])",
                ),
                field(
                    "swap_faction",
                    "bool",
                    false,
                    "Swap BE/NF classnames, models, props (default true)",
                ),
                field(
                    "repair_existing",
                    "bool",
                    false,
                    "Delete destination-half non-spanning items first (default true)",
                ),
            ],
            json!({"cmd":"apply_symmetry","mode":"point180","source_side":"auto","center_xy":[0.0,0.0],"swap_faction":true,"repair_existing":true}),
        )),
        "swap_selection_be_nf" => Some((
            "Swap BE <-> NF classname, model, faction properties, and targetname tokens on matching entity IDs in one undo step.",
            vec![field(
                "target_ids",
                "array<string>",
                true,
                "Entity IDs/names to swap",
            )],
            json!({"cmd":"swap_selection_be_nf","target_ids":["e-xxxxx"]}),
        )),
        _ => None,
    }
}
