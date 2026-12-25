use serde_json::{Value, json};

use crate::describe::{DescribeField, field};

/// Concise expected JSON shapes for Paket 4.1b commands (error recovery hints).
pub(crate) fn expected_command_shape_4b(cmd: &str) -> Option<&'static str> {
    match cmd {
        "arch_shape" => Some(
            r#"{"cmd":"arch_shape","name":"arch1","origin":[0,0,0],"shape":"arch","width_hu":256,"depth_hu":64,"wall_height_hu":128,"arch_rise_hu":96,"thickness_hu":32,"segments":8}"#,
        ),
        "polygon_block" => Some(
            r#"{"cmd":"polygon_block","name":"poly1","points_xy":[[0,0],[128,0],[128,64],[64,64],[64,128],[0,128]],"z_min":0,"z_max":32}"#,
        ),
        "build_recipe" => Some(
            r#"{"cmd":"build_recipe","name":"gate1","recipe":"mountain_tunnel_blast_gate","origin":[0,0,0],"yaw_deg":0}"#,
        ),
        _ => None,
    }
}

/// Detailed `describe(command, ...)` entries for Paket 4.1b commands.
pub(crate) fn describe_command_4b(
    lower: &str,
) -> Option<(&'static str, Vec<DescribeField>, Value)> {
    match lower {
        "arch_shape" => Some((
            "Generate a parametric convex architecture shape (arch, tunnel, cylinder, wedge, stairs). Stairs playerclip and tunnel 16-HU NODRAW seal collar stay in worldspawn even when tie_to_detail is true.",
            vec![
                field("name", "string", false, "Prefix for generated block names"),
                field(
                    "origin",
                    "PositionSpec",
                    true,
                    "Base anchor position [x,y,z] or anchor expression",
                ),
                field(
                    "shape",
                    "arch|tunnel|cylinder|wedge|stairs",
                    true,
                    "Flattened shape variant selector",
                ),
                field("yaw_deg", "f64", false, "Z rotation in degrees (default 0)"),
                field(
                    "material",
                    "string",
                    false,
                    "Primary material (default DEV/DEV_MEASUREWALL01A)",
                ),
                field(
                    "tie_to_detail",
                    "bool",
                    false,
                    "Tie visual brushes to func_detail (keeps seal/playerclip in worldspawn)",
                ),
                field("width_hu", "f64", false, "Span width in HU (arch, stairs)"),
                field(
                    "clear_width_hu",
                    "f64",
                    false,
                    "Clear interior span width in HU (tunnel)",
                ),
                field(
                    "depth_hu",
                    "f64",
                    false,
                    "Front-to-back thickness in HU (arch)",
                ),
                field(
                    "length_hu",
                    "f64",
                    false,
                    "Length along +Y in HU (tunnel, stairs)",
                ),
                field(
                    "wall_height_hu",
                    "f64",
                    false,
                    "Vertical springline wall height in HU (arch, tunnel)",
                ),
                field(
                    "arch_rise_hu",
                    "f64",
                    false,
                    "Semi-elliptical vault rise in HU (arch, tunnel)",
                ),
                field(
                    "thickness_hu",
                    "f64",
                    false,
                    "Shell/voussoir thickness >= 8 HU (arch, tunnel)",
                ),
                field(
                    "segments",
                    "u32",
                    false,
                    "Vault segments (arch 4..16, tunnel 4..12; default 8)",
                ),
                field(
                    "liner_material",
                    "string",
                    false,
                    "Soffit/inner liner material (tunnel)",
                ),
                field(
                    "seal_collar",
                    "bool",
                    false,
                    "Emit 16-HU TOOLS/TOOLSNODRAW VIS collar in worldspawn (tunnel, default true)",
                ),
                field("radius_hu", "f64", false, "Outer radius in HU (cylinder)"),
                field(
                    "height_hu",
                    "f64",
                    false,
                    "Total height in HU (cylinder, stairs)",
                ),
                field(
                    "sides",
                    "u32",
                    false,
                    "Polygon side count 3..32 (cylinder, default 12)",
                ),
                field(
                    "hollow_thickness_hu",
                    "f64",
                    false,
                    "Optional ring wall thickness for hollow cylinder",
                ),
                field(
                    "size",
                    "[f64;3]",
                    false,
                    "Bounding extents [x,y,z] for wedge rising along +Y",
                ),
                field(
                    "step_count",
                    "u32",
                    false,
                    "Number of stair treads 2..64 (stairs, default 8)",
                ),
                field(
                    "auto_player_clip",
                    "bool",
                    false,
                    "Emit TOOLS/TOOLSPLAYERCLIP ramp in worldspawn (stairs, default true)",
                ),
            ],
            json!({"cmd":"arch_shape","name":"gate_arch","origin":[0,0,0],"shape":"arch","width_hu":256,"depth_hu":64,"wall_height_hu":128,"arch_rise_hu":96,"thickness_hu":32,"segments":8}),
        )),
        "polygon_block" => Some((
            "Decompose a simple 2D polygon (convex or concave) into minimal convex prisms extruded across [z_min, z_max]. Rejects self-intersections, zero-area polygons, and micro-slivers.",
            vec![
                field("name", "string", false, "Prefix for generated block names"),
                field(
                    "points_xy",
                    "array<[f64;2]>",
                    true,
                    "Ordered 2D footprint vertices [x,y] (>= 3 corners)",
                ),
                field("z_min", "f64", true, "Bottom elevation in HU"),
                field("z_max", "f64", true, "Top elevation in HU (> z_min)"),
                field("material", "string", false, "Face material path"),
                field(
                    "tie_classname",
                    "string",
                    false,
                    "Optional brush entity class (e.g. func_detail) to tie prisms into",
                ),
            ],
            json!({"cmd":"polygon_block","name":"l_pad","points_xy":[[0,0],[192,0],[192,64],[64,64],[64,192],[0,192]],"z_min":0,"z_max":32,"material":"CONCRETE/CONCRETEFLOOR001A"}),
        )),
        "build_recipe" => Some((
            "Build a curated symmetric Empires architecture or defense recipe: symmetric_bridge, symmetric_bunker, retaining_wall, or mountain_tunnel_blast_gate (with 16-HU NODRAW VIS collar, split locked func_door leaves, logic_relay I/O, light_spot, and beacons).",
            vec![
                field("name", "string", false, "Prefix for blocks and entities"),
                field(
                    "recipe",
                    "symmetric_bridge|symmetric_bunker|retaining_wall|mountain_tunnel_blast_gate",
                    true,
                    "Recipe identifier",
                ),
                field(
                    "origin",
                    "PositionSpec",
                    true,
                    "Base center position [x,y,z] or anchor expression",
                ),
                field("yaw_deg", "f64", false, "Z rotation in degrees (default 0)"),
                field(
                    "width_hu",
                    "f64",
                    false,
                    "Optional width override (bridge/gate clamped >= 256 HU)",
                ),
                field("length_hu", "f64", false, "Optional length override in HU"),
                field(
                    "height_hu",
                    "f64",
                    false,
                    "Optional height override (gate clamped >= 192 HU)",
                ),
                field(
                    "material",
                    "string",
                    false,
                    "Primary concrete/wall material",
                ),
            ],
            json!({"cmd":"build_recipe","name":"blast_gate","recipe":"mountain_tunnel_blast_gate","origin":[0,0,0],"yaw_deg":0,"width_hu":320,"length_hu":320,"height_hu":256}),
        )),
        _ => None,
    }
}
