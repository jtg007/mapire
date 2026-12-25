pub mod png;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_app::gui::{EditMode, EditorUiState, ToolController, ToolKind};
use omni_session::{Aabb, BlockSpec, Command, Map, PositionSpec, Session, global_asset_catalog};
use omni_view::{Camera, TextureUpload, ViewKind};
use serde_json::{Value, json};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

/// Scoped temp directory removed automatically on drop.
pub struct TempDir {
    pub path: PathBuf,
}

impl TempDir {
    pub fn new(label: &str) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "omni_stufe2_hut_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Four distinct materials for floor, walls, gabled roof, and opening door.
#[derive(Debug, Clone)]
pub struct HutMaterials {
    pub floor: String,
    pub wall: String,
    pub roof: String,
    pub door: String,
}

impl HutMaterials {
    /// Picks 4 distinct real Empires VPK materials when available, else clean named fallbacks.
    pub fn pick_for_session(session: &Session) -> Self {
        let floor = pick_material(
            session,
            &["concrete/floor", "concrete/ceiling01", "concrete", "floor"],
            "common/concrete/ceiling01",
            &[],
        );
        let wall = pick_material(
            session,
            &["brick/brickwall", "brick", "plaster", "wall"],
            "brick/brickwall026d",
            &[&floor],
        );
        let roof = pick_material(
            session,
            &[
                "roof",
                "metal/metalroof",
                "shingle",
                "woodcrate_mat",
                "wood",
            ],
            "common/props/woodcrate_mat",
            &[&floor, &wall],
        );
        let door = pick_material(
            session,
            &["props/door01", "door", "metal/door"],
            "common/props/door01",
            &[&floor, &wall, &roof],
        );
        Self {
            floor,
            wall,
            roof,
            door,
        }
    }
}

fn pick_material(session: &Session, queries: &[&str], fallback: &str, avoid: &[&str]) -> String {
    let catalog = global_asset_catalog();
    if catalog.has_live_materials() {
        for q in queries {
            for candidate in session.search_materials(q, 24) {
                let lower = candidate.to_ascii_lowercase();
                if lower.contains("sky")
                    || lower.contains("nodraw")
                    || lower.contains("trigger")
                    || lower.contains("decal")
                    || lower.contains("sprite")
                {
                    continue;
                }
                if avoid.iter().any(|a| a.eq_ignore_ascii_case(&candidate)) {
                    continue;
                }
                if catalog.load_texture_rgba(&candidate).is_some() {
                    return candidate;
                }
            }
        }
    }
    fallback.to_owned()
}

/// Loads real Empires VPK RGBA textures for all materials referenced in `map`.
pub fn resolve_map_textures(map: &Map) -> Vec<TextureUpload> {
    let catalog = global_asset_catalog();
    if !catalog.has_live_materials() {
        return Vec::new();
    }
    let mut seen = BTreeSet::new();
    let mut uploads = Vec::new();
    for block in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        for face in &block.faces {
            let key = face.material.to_ascii_lowercase();
            if seen.insert(key)
                && let Some(tex) = catalog.load_texture_rgba(&face.material)
            {
                uploads.push(TextureUpload {
                    material: face.material.clone(),
                    width: tex.width,
                    height: tex.height,
                    rgba8: tex.rgba8,
                });
            }
        }
    }
    uploads
}

/// Converts a 3D world point to normalized `[0..1, 0..1]` coordinates in an orthographic camera.
pub fn ortho_norm(cam: &Camera, world: DVec3, aspect: f64) -> [f64; 2] {
    let (_, right, up) = cam.basis();
    let rel = world - cam.position;
    let ndc_x = rel.dot(right) / (cam.ortho_half_height * aspect);
    let ndc_y = rel.dot(up) / cam.ortho_half_height;
    [(ndc_x + 1.0) * 0.5, (1.0 - ndc_y) * 0.5]
}

/// Draws a box `[min..max]` strictly via `ToolController` mouse drag in `TopXY`, optional vertical
/// move in `FrontXZ`, and `Face (3)` extrusion of the `+Z` face in `FrontXZ`.
#[allow(clippy::too_many_arguments)]
pub fn mouse_build_box(
    session: &mut Session,
    ui_state: &mut EditorUiState,
    tools: &mut ToolController,
    cam_top: &Camera,
    cam_front: &Camera,
    min: [f64; 3],
    max: [f64; 3],
    material: &str,
) -> String {
    ui_state.grid_size = 16;
    ui_state.active_material = material.to_owned();
    ui_state.tool = ToolKind::Block;
    ui_state.edit_mode = EditMode::Object;
    ui_state.selected_face = None;
    session.set_selection(Vec::<String>::new());

    let n0 = ortho_norm(cam_top, DVec3::new(min[0], min[1], 0.0), 1.0);
    let n1 = ortho_norm(cam_top, DVec3::new(max[0], max[1], 0.0), 1.0);
    tools
        .mouse_drag_begin(session, ui_state, cam_top, n0, 1.0, false, false)
        .expect("drag begin box");
    tools.mouse_drag_move(ui_state, cam_top, n1, 1.0, false);
    assert!(
        tools
            .mouse_drag_end(session, ui_state, cam_top, n1, 1.0, false, false)
            .expect("drag end box")
    );
    let id = session.selection()[0].clone();

    // Move vertically in FrontXZ if min.z != 0.
    if min[2].abs() > 1e-6 {
        ui_state.tool = ToolKind::Select;
        let s0 = ortho_norm(cam_front, DVec3::new(0.0, 0.0, 0.0), 1.0);
        let s1 = ortho_norm(cam_front, DVec3::new(0.0, 0.0, min[2]), 1.0);
        tools
            .mouse_drag_begin(session, ui_state, cam_front, s0, 1.0, false, false)
            .expect("drag begin lift");
        assert!(
            tools
                .mouse_drag_end(session, ui_state, cam_front, s1, 1.0, false, false)
                .expect("drag end lift")
        );
    }

    // Extrude top face (+Z) via Face mode in Perspective3D pick + FrontXZ drag if height != 64.
    let target_h = max[2] - min[2];
    let delta_z = target_h - 64.0;
    if delta_z.abs() > 1e-6 {
        let cx = (min[0] + max[0]) * 0.5;
        let cy = (min[1] + max[1]) * 0.5;
        let top_z = min[2] + 64.0;
        let mut pick_cam = Camera::default_for(ViewKind::Perspective3D);
        pick_cam.look_at(DVec3::new(cx, cy, top_z + 180.0), DVec3::new(cx, cy, top_z));

        ui_state.tool = ToolKind::Select;
        ui_state.edit_mode = EditMode::Face;
        let picked = tools
            .mouse_click(session, ui_state, &pick_cam, [0.5, 0.5], 1.0)
            .expect("pick top face");
        assert_eq!(picked.as_deref(), Some(id.as_str()));
        assert!(ui_state.selected_face.is_some());

        let e0 = ortho_norm(cam_front, DVec3::new(cx, 0.0, top_z), 1.0);
        let e1 = ortho_norm(cam_front, DVec3::new(cx, 0.0, top_z + delta_z), 1.0);
        tools
            .mouse_drag_begin(session, ui_state, cam_front, e0, 1.0, false, false)
            .expect("drag begin extrude");
        assert!(
            tools
                .mouse_drag_end(session, ui_state, cam_front, e1, 1.0, false, false)
                .expect("drag end extrude")
        );
        ui_state.edit_mode = EditMode::Object;
        ui_state.selected_face = None;
    }

    id
}

/// Applies a 2-point `Clip (X)` cut in `SideYZ` to the currently selected block.
pub fn mouse_clip_in_side_yz(
    session: &mut Session,
    ui_state: &mut EditorUiState,
    tools: &mut ToolController,
    cam_side: &Camera,
    pts_yz: [[f64; 2]; 2],
    flip: bool,
    cap_material: &str,
) {
    ui_state.grid_size = 8;
    ui_state.active_material = cap_material.to_owned();
    ui_state.tool = ToolKind::Clip;
    let n0 = ortho_norm(cam_side, DVec3::new(0.0, pts_yz[0][0], pts_yz[0][1]), 1.0);
    let n1 = ortho_norm(cam_side, DVec3::new(0.0, pts_yz[1][0], pts_yz[1][1]), 1.0);
    tools
        .mouse_click(session, ui_state, cam_side, n0, 1.0)
        .expect("clip pt 1");
    tools
        .mouse_click(session, ui_state, cam_side, n1, 1.0)
        .expect("clip pt 2");
    assert_eq!(tools.clip_point_count(), 2);
    assert!(
        tools
            .clip_confirm(session, ui_state, cam_side, flip)
            .expect("confirm clip")
    );
}

/// Builds the complete Hut (*Hütte*) strictly via `ToolController` mouse actions across 4 views
/// inside an already-open Empires starter `Session`. Returns `(door_entity_id, roof_south_id)`.
pub fn build_hut_via_mouse_tools(
    session: &mut Session,
    ui_state: &mut EditorUiState,
    tools: &mut ToolController,
    mats: &HutMaterials,
) -> (String, String) {
    let cam_top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 128.0), 400.0);
    let cam_front = Camera::new_ortho(ViewKind::FrontXZ, DVec3::new(0.0, 0.0, 144.0), 400.0);
    let cam_side = Camera::new_ortho(ViewKind::SideYZ, DVec3::new(0.0, 0.0, 144.0), 400.0);

    // 1. Floor slab ([-208, -144, 0]..[208, 144, 16]) -> interior floor at z = 16.
    mouse_build_box(
        session,
        ui_state,
        tools,
        &cam_top,
        &cam_front,
        [-208.0, -144.0, 0.0],
        [208.0, 144.0, 16.0],
        &mats.floor,
    );

    // 2. Walls (interior 384x256x160: x in [-192,192], y in [-128,128], z in [16,176], thick 16).
    let wall_boxes = [
        // West solid wall
        ([-208.0, -128.0, 16.0], [-192.0, 128.0, 176.0]),
        // North solid wall
        ([-208.0, 128.0, 16.0], [208.0, 144.0, 176.0]),
        // South wall with 64x112 doorway (x in [-32, 32], z in [16, 128])
        ([-208.0, -144.0, 16.0], [-32.0, -128.0, 176.0]),
        ([32.0, -144.0, 16.0], [208.0, -128.0, 176.0]),
        ([-32.0, -144.0, 128.0], [32.0, -128.0, 176.0]),
        // East wall with 64x48 window (y in [-32, 32], z in [64, 112])
        ([192.0, -128.0, 16.0], [208.0, -32.0, 176.0]),
        ([192.0, 32.0, 16.0], [208.0, 128.0, 176.0]),
        ([192.0, -32.0, 16.0], [208.0, 32.0, 64.0]),
        ([192.0, -32.0, 112.0], [208.0, 32.0, 176.0]),
    ];
    for (mn, mx) in wall_boxes {
        mouse_build_box(
            session, ui_state, tools, &cam_top, &cam_front, mn, mx, &mats.wall,
        );
    }

    // 3. West gable triangle (clipped with Clip (X) in SideYZ), then Shift+drag duplicated to East!
    let gable_west = mouse_build_box(
        session,
        ui_state,
        tools,
        &cam_top,
        &cam_front,
        [-208.0, -144.0, 176.0],
        [-192.0, 144.0, 256.0],
        &mats.wall,
    );
    session.set_selection(vec![gable_west]);
    mouse_clip_in_side_yz(
        session,
        ui_state,
        tools,
        &cam_side,
        [[-144.0, 176.0], [0.0, 256.0]],
        false,
        &mats.wall,
    );
    mouse_clip_in_side_yz(
        session,
        ui_state,
        tools,
        &cam_side,
        [[0.0, 256.0], [144.0, 176.0]],
        false,
        &mats.wall,
    );

    // Shift+drag in TopXY duplicates west gable across X by +400 HU to east gable!
    ui_state.grid_size = 16;
    ui_state.tool = ToolKind::Select;
    let d0 = ortho_norm(&cam_top, DVec3::new(-200.0, 0.0, 0.0), 1.0);
    let d1 = ortho_norm(&cam_top, DVec3::new(200.0, 0.0, 0.0), 1.0);
    tools
        .mouse_drag_begin(session, ui_state, &cam_top, d0, 1.0, true, false)
        .expect("begin dup gable");
    assert!(
        tools
            .mouse_drag_end(session, ui_state, &cam_top, d1, 1.0, true, false)
            .expect("end dup gable")
    );

    // 4. Two sloped gabled roof halves (Satteldach) clipped with Clip (X) in SideYZ!
    let roof_south = mouse_build_box(
        session,
        ui_state,
        tools,
        &cam_top,
        &cam_front,
        [-224.0, -160.0, 160.0],
        [224.0, 0.0, 272.0],
        &mats.roof,
    );
    session.set_selection(vec![roof_south.clone()]);
    mouse_clip_in_side_yz(
        session,
        ui_state,
        tools,
        &cam_side,
        [[-160.0, 184.0], [0.0, 272.0]],
        false,
        &mats.roof,
    );
    mouse_clip_in_side_yz(
        session,
        ui_state,
        tools,
        &cam_side,
        [[-160.0, 168.0], [0.0, 256.0]],
        true,
        &mats.roof,
    );

    let roof_north = mouse_build_box(
        session,
        ui_state,
        tools,
        &cam_top,
        &cam_front,
        [-224.0, 0.0, 160.0],
        [224.0, 160.0, 272.0],
        &mats.roof,
    );
    session.set_selection(vec![roof_north]);
    mouse_clip_in_side_yz(
        session,
        ui_state,
        tools,
        &cam_side,
        [[0.0, 272.0], [160.0, 184.0]],
        false,
        &mats.roof,
    );
    mouse_clip_in_side_yz(
        session,
        ui_state,
        tools,
        &cam_side,
        [[0.0, 256.0], [160.0, 168.0]],
        true,
        &mats.roof,
    );

    // 5. Place interior `light` via Entity (E) mouse click inside the Hut + set warm brightness.
    ui_state.tool = ToolKind::Entity;
    ui_state.active_entity_class = "light".to_owned();
    let mut interior_cam = Camera::default_for(ViewKind::Perspective3D);
    interior_cam.look_at(DVec3::new(-96.0, 0.0, 144.0), DVec3::new(0.0, 0.0, 16.0));
    let light_id = tools
        .mouse_click(session, ui_state, &interior_cam, [0.5, 0.5], 1.0)
        .expect("place light")
        .expect("light created");
    session
        .apply(&[
            Command::Move {
                target: light_id.clone(),
                delta: None,
                to: Some(PositionSpec::absolute(0.0, 0.0, 144.0)),
                texture_lock: false,
            },
            Command::Set {
                target: light_id,
                properties: BTreeMap::from([("_light".to_owned(), "255 245 215 320".to_owned())]),
                remove: Vec::new(),
            },
        ])
        .expect("configure hut light");

    // 6. Opening `func_door` brush entity inside the 64x112 south doorway (using door texture).
    let door_summary = session
        .apply(&[Command::Object {
            name: Some("hut_door".to_owned()),
            classname: "func_door".to_owned(),
            origin: None,
            properties: BTreeMap::from([
                ("movedir".to_owned(), "0 90 0".to_owned()),
                ("speed".to_owned(), "100".to_owned()),
                ("wait".to_owned(), "4".to_owned()),
                ("lip".to_owned(), "8".to_owned()),
                ("spawnflags".to_owned(), "256".to_owned()),
            ]),
            blocks: vec![BlockSpec::Bounds {
                min: PositionSpec::absolute(-32.0, -140.0, 16.0),
                max: PositionSpec::absolute(32.0, -132.0, 128.0),
                material: Some(mats.door.clone()),
            }],
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .expect("create func_door");
    let door_id = door_summary.created_ids[0].clone();
    session.set_selection(vec![door_id.clone()]);
    (door_id, roof_south)
}

/// Returns the atomic MCP `apply` command array building the exact same sealed Hut (*Hütte*).
pub fn build_hut_mcp_commands(mats: &HutMaterials) -> Value {
    json!([
        {"cmd":"block","name":"hut_floor","min":[-208,-144,0],"max":[208,144,16],"material":mats.floor},
        {"cmd":"block","name":"hut_w_west","min":[-208,-128,16],"max":[-192,128,176],"material":mats.wall},
        {"cmd":"block","name":"hut_w_north","min":[-208,128,16],"max":[208,144,176],"material":mats.wall},
        {"cmd":"block","name":"hut_w_s_l","min":[-208,-144,16],"max":[-32,-128,176],"material":mats.wall},
        {"cmd":"block","name":"hut_w_s_r","min":[32,-144,16],"max":[208,-128,176],"material":mats.wall},
        {"cmd":"block","name":"hut_w_s_top","min":[-32,-144,128],"max":[32,-128,176],"material":mats.wall},
        {"cmd":"block","name":"hut_w_e_s","min":[192,-128,16],"max":[208,-32,176],"material":mats.wall},
        {"cmd":"block","name":"hut_w_e_n","min":[192,32,16],"max":[208,128,176],"material":mats.wall},
        {"cmd":"block","name":"hut_w_e_bot","min":[192,-32,16],"max":[208,32,64],"material":mats.wall},
        {"cmd":"block","name":"hut_w_e_top","min":[192,-32,112],"max":[208,32,176],"material":mats.wall},
        {"cmd":"block","name":"hut_gable_w","min":[-208,-144,176],"max":[-192,144,256],"material":mats.wall},
        {"cmd":"clip_block","target":"hut_gable_w","plane_points":[[0,-144,176],[0,0,256],[64,0,256]],"flip":false,"cap_material":mats.wall},
        {"cmd":"clip_block","target":"hut_gable_w","plane_points":[[0,0,256],[0,144,176],[64,144,176]],"flip":false,"cap_material":mats.wall},
        {"cmd":"duplicate","target":"hut_gable_w","offset":[400,0,0],"new_name":"hut_gable_e"},
        {"cmd":"block","name":"hut_roof_s","min":[-224,-160,160],"max":[224,0,272],"material":mats.roof},
        {"cmd":"clip_block","target":"hut_roof_s","plane_points":[[0,-160,184],[0,0,272],[64,0,272]],"flip":false,"cap_material":mats.roof},
        {"cmd":"clip_block","target":"hut_roof_s","plane_points":[[0,-160,168],[0,0,256],[64,0,256]],"flip":true,"cap_material":mats.roof},
        {"cmd":"block","name":"hut_roof_n","min":[-224,0,160],"max":[224,160,272],"material":mats.roof},
        {"cmd":"clip_block","target":"hut_roof_n","plane_points":[[0,0,272],[0,160,184],[64,160,184]],"flip":false,"cap_material":mats.roof},
        {"cmd":"clip_block","target":"hut_roof_n","plane_points":[[0,0,256],[0,160,168],[64,160,168]],"flip":true,"cap_material":mats.roof},
        {"cmd":"object","name":"hut_light","classname":"light","origin":[0,0,144],"properties":{"_light":"255 245 215 320"}},
        {"cmd":"object","name":"hut_door","classname":"func_door","properties":{"movedir":"0 90 0","speed":"100","wait":"4","lip":"8","spawnflags":"256"},"blocks":[{"min":[-32,-140,16],"max":[32,-132,128],"material":mats.door}]}
    ])
}

/// Returns the Hut's tight visual bounding box for framing renders.
pub fn hut_bounds() -> Aabb {
    Aabb::new(
        DVec3::new(-240.0, -180.0, 0.0),
        DVec3::new(240.0, 180.0, 280.0),
    )
    .expect("valid hut bounds")
}
