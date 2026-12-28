use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use glam::{DVec3, Vec4};
use omni_map::{Aabb, Block, Entity, Face, Map, Plane};
use omni_view::{
    Camera, OverlayState, PickHit, QuadCameras, Ray, SceneMeshBuilder, ScenePicker, SelectionState,
    ViewKind, ViewportLayout, compute_hammer_uv, encode_rgba_png, entity_color,
    generate_fallback_rgba, snap_to_grid,
};

#[test]
fn canonical_mesh_matches_block_reconstruct_and_hammer_uvs() {
    // Exact Hammer UV formula: u = dot(pos, u.axis) / u.scale / tex_w + u.offset / tex_w
    let mut face = Face::new(
        Plane::from_normal_distance(DVec3::Z, 0.0).unwrap(),
        "dev/floor",
    );
    face.u_axis.offset = 32.0;
    face.v_axis.offset = 16.0;
    let pt = DVec3::new(128.0, 64.0, 0.0);

    let uv_default = compute_hammer_uv(&face, pt, 256, 256);
    assert!((uv_default[0] - 2.125).abs() < 1e-6);
    assert!((uv_default[1] - (-0.9375)).abs() < 1e-6);

    let uv_512 = compute_hammer_uv(&face, pt, 512, 128);
    assert!((uv_512[0] - 1.0625).abs() < 1e-6);
    assert!((uv_512[1] - (-1.875)).abs() < 1e-6);

    // "Eine Karte": view mesh corners match Block::reconstruct() for oblique clipped geometry.
    let mut map = Map::new();
    let mut wedge = Block::from_aabb(
        "w1",
        DVec3::ZERO,
        DVec3::new(128.0, 128.0, 128.0),
        "dev/wall",
    )
    .unwrap();
    wedge
        .clip_by_plane(
            Plane::from_normal_distance(DVec3::new(1.0, 0.0, 1.0), 128.0 / 2.0_f64.sqrt()).unwrap(),
            "dev/roof",
        )
        .unwrap();
    let expected_rec = wedge.reconstruct().unwrap();
    map.blocks.push(wedge);

    let mesh = SceneMeshBuilder::build(
        &map,
        &SelectionState::default(),
        &OverlayState::default(),
        &BTreeMap::new(),
        true,
    );
    let expected_verts: usize = expected_rec.faces.iter().map(|f| f.vertices.len()).sum();
    assert_eq!(mesh.solid_vertices.len(), expected_verts);
    assert!(!mesh.wireframe_vertices.is_empty());

    for expected_face in &expected_rec.faces {
        for &corner in &expected_face.vertices {
            let c32 = corner.as_vec3().to_array();
            assert!(
                mesh.solid_vertices.iter().any(|v| {
                    (v.position[0] - c32[0]).abs() < 1e-4
                        && (v.position[1] - c32[1]).abs() < 1e-4
                        && (v.position[2] - c32[2]).abs() < 1e-4
                }),
                "reconstructed corner {corner:?} missing from view mesh"
            );
        }
    }

    // Distinct category fallback textures and entity colors.
    let (_, _, sky) = generate_fallback_rgba("tools/toolsskybox");
    let (_, _, nodraw) = generate_fallback_rgba("tools/toolsnodraw");
    let (_, _, wall) = generate_fallback_rgba("brick/wall01");
    assert_ne!(sky, nodraw);
    assert_ne!(sky, wall);
    assert_ne!(
        entity_color("emp_imp_commander"),
        entity_color("emp_nf_commander")
    );
    assert_ne!(entity_color("light"), entity_color("emp_resource_point"));
}

#[test]
fn camera_controls_and_four_view_work_plane_drags() {
    let mut cam = Camera::new_perspective(DVec3::new(0.0, 0.0, 64.0), 0.0, 0.0);
    cam.fly(1.0, 0.0, 0.5, 32.0);
    assert!((cam.position - DVec3::new(32.0, 0.0, 80.0)).length() < 1e-6);

    let before_pan = cam.position;
    cam.pan(0.1, -0.1, 16.0 / 9.0);
    assert!((cam.position - before_pan).length() > 1.0);

    let before_zoom = cam.position;
    cam.zoom(2.0);
    assert!((cam.position - before_zoom).length() > 100.0);

    let vp = cam.view_proj_matrix(16.0 / 9.0);
    let target_pt = cam.position + cam.basis().0 * 200.0;
    let clip = vp
        * Vec4::new(
            target_pt.x as f32,
            target_pt.y as f32,
            target_pt.z as f32,
            1.0,
        );
    let ndc_z = clip.z / clip.w;
    assert!(
        ndc_z > 0.0 && ndc_z < 1.0,
        "expected wgpu depth in (0, 1), got {ndc_z}"
    );

    // Verify work-plane drag deltas in all 3 orthographic views + perspective XY plane.
    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::ZERO, 256.0);
    let d_top = top
        .drag_delta([0.5, 0.5], [0.75, 0.25], 1.0, DVec3::ZERO)
        .expect("TopXY drag");
    assert!((d_top - DVec3::new(128.0, 128.0, 0.0)).length() < 1e-6);

    let front = Camera::new_ortho(ViewKind::FrontXZ, DVec3::ZERO, 256.0);
    let d_front = front
        .drag_delta([0.5, 0.5], [0.75, 0.25], 1.0, DVec3::ZERO)
        .expect("FrontXZ drag");
    assert!((d_front - DVec3::new(128.0, 0.0, 128.0)).length() < 1e-6);

    let side = Camera::new_ortho(ViewKind::SideYZ, DVec3::ZERO, 256.0);
    let d_side = side
        .drag_delta([0.5, 0.5], [0.75, 0.25], 1.0, DVec3::ZERO)
        .expect("SideYZ drag");
    assert!((d_side - DVec3::new(0.0, 128.0, 128.0)).length() < 1e-6);

    let mut angled = Camera::default_for(ViewKind::Perspective3D);
    angled.look_at(DVec3::new(0.0, -256.0, 256.0), DVec3::ZERO);
    let d_persp = angled
        .drag_delta([0.5, 0.5], [0.6, 0.5], 1.0, DVec3::ZERO)
        .expect("Perspective XY drag");
    assert!(d_persp.x > 0.0 && d_persp.z.abs() < 1e-6);

    // Frame bounds across QuadCameras and verify sub-viewport layout.
    let mut quad = QuadCameras::default();
    let bounds = Aabb::new(DVec3::new(0.0, 0.0, 0.0), DVec3::new(512.0, 256.0, 192.0)).unwrap();
    quad.frame_all(&bounds);
    assert!((quad.top.position - bounds.center()).length() < 1e-6);
    assert_eq!(ViewportLayout::Quad.sub_viewports(1280, 720).len(), 4);
    assert_eq!(
        snap_to_grid(DVec3::new(19.0, -33.0, 7.9), 16.0),
        DVec3::new(16.0, -32.0, 0.0)
    );
}

#[test]
fn rotated_entity_obb_picking_and_cut_z() {
    let mut map = Map::new();
    map.entities.push(
        Entity::point("low_light", "light")
            .with_property("origin", "0 0 32")
            .with_property("angles", "0 30 0"),
    );
    map.entities.push(
        Entity::point("high_light", "light")
            .with_property("origin", "0 0 160")
            .with_property("angles", "0 60 0"),
    );

    let picker = ScenePicker::build(&map, &BTreeSet::new());
    let ray_down = Ray {
        origin: DVec3::new(0.0, 0.0, 500.0),
        dir: -DVec3::Z,
    };
    assert!(matches!(
        picker.pick(ray_down),
        Some(PickHit::Entity { entity_id, .. }) if entity_id == "high_light"
    ));
    // With cut_z = 96, high_light is skipped and low_light is picked.
    assert!(matches!(
        picker.pick_with_cut_z(ray_down, Some(96.0)),
        Some(PickHit::Entity { entity_id, .. }) if entity_id == "low_light"
    ));
}

#[test]
fn png_encoder_round_trips_and_compresses() {
    let mut rgba = vec![0u8; 200 * 100 * 4];
    for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
        px[0] = (i % 251) as u8;
        px[1] = ((i * 7) % 251) as u8;
        px[2] = ((i * 13) % 251) as u8;
        px[3] = 255;
    }

    let encoded = encode_rgba_png(200, 100, &rgba).expect("multi-block PNG encode");
    let (pw, ph, decoded) = parse_and_validate_png(&encoded).expect("valid PNG chunks & CRCs");
    assert_eq!((pw, ph), (200, 100));
    assert_eq!(decoded, rgba);

    let flat = encode_rgba_png(200, 100, &[90; 200 * 100 * 4]).expect("flat PNG encode");
    assert!(flat.len() < 2_000, "flat image takes {} bytes", flat.len());
}

pub(crate) fn parse_and_validate_png(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 8 || bytes[..8] != SIG {
        return Err("missing PNG signature".to_owned());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let data_start = pos + 8;
        let data_end = data_start + len;
        if data_end + 4 > bytes.len() {
            return Err("truncated PNG chunk".to_owned());
        }
        let data = &bytes[data_start..data_end];
        let expected_crc = u32::from_be_bytes(bytes[data_end..data_end + 4].try_into().unwrap());
        if expected_crc != test_crc32(&ctype, data) {
            return Err(format!(
                "CRC mismatch in chunk {:?}",
                std::str::from_utf8(&ctype)
            ));
        }

        match &ctype {
            b"IHDR" => {
                if data.len() != 13 || data[8] != 8 || data[9] != 6 {
                    return Err("invalid IHDR".to_owned());
                }
                width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                saw_ihdr = true;
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => {
                saw_iend = true;
                pos = data_end + 4;
                break;
            }
            _ => {}
        }
        pos = data_end + 4;
    }

    if !saw_ihdr || !saw_iend || pos != bytes.len() {
        return Err("incomplete PNG chunk sequence".to_owned());
    }
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(idat.as_slice())
        .read_to_end(&mut raw)
        .map_err(|err| format!("invalid zlib stream: {err}"))?;

    let stride = (width as usize) * 4;
    let mut rgba: Vec<u8> = Vec::with_capacity(stride * (height as usize));
    for row in raw.chunks(stride + 1) {
        for (x, &byte) in row[1..].iter().enumerate() {
            let left = if x >= 4 { rgba[rgba.len() - 4] } else { 0 };
            let up = rgba
                .len()
                .checked_sub(stride)
                .map_or(0, |above| rgba[above]);
            rgba.push(byte.wrapping_add(match row[0] {
                0 => 0,
                1 => left,
                2 => up,
                other => return Err(format!("unexpected scanline filter {other}")),
            }));
        }
    }
    Ok((width, height, rgba))
}

fn test_crc32(ctype: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in ctype.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

#[test]
fn unselected_func_detail_omits_edge_wireframe_while_selected_and_buttons_keep_it() {
    let make_rock = || {
        Block::from_aabb(
            "rock_b1",
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(64.0, 64.0, 48.0),
            "bigcannon/rock_slate",
        )
        .expect("rock block")
    };
    let mut map_world = Map::new();
    map_world.blocks.push(make_rock());

    let mut map_detail = Map::new();
    map_detail
        .entities
        .push(Entity::brush("ent_rock", "func_detail", vec![make_rock()]));

    let dims = BTreeMap::new();
    let overlays = OverlayState::default();

    // Unselected func_detail in normal mode emits no extra polygon edge lines beyond worldspawn.
    let mesh_world = SceneMeshBuilder::build(
        &map_world,
        &SelectionState::default(),
        &overlays,
        &dims,
        false,
    );
    let mesh_clean = SceneMeshBuilder::build(
        &map_detail,
        &SelectionState::default(),
        &overlays,
        &dims,
        false,
    );
    assert_eq!(
        mesh_clean.line_vertices.len(),
        mesh_world.line_vertices.len(),
        "unselected func_detail must match worldspawn (no brush-entity edge wireframe)"
    );
    assert!(
        !mesh_clean.solid_vertices.is_empty(),
        "func_detail solid mesh must still render"
    );

    // Unselected func_detail in Wireframe mode: emits full wireframe edges.
    let mesh_wire = SceneMeshBuilder::build(
        &map_detail,
        &SelectionState::default(),
        &overlays,
        &dims,
        true,
    );
    assert!(
        !mesh_wire.wireframe_vertices.is_empty(),
        "func_detail must still emit wireframe edges in Wireframe display mode"
    );

    // Selected func_detail: emits selection outline + cage lines.
    let mut sel = SelectionState::default();
    sel.selected_entities.insert("ent_rock".to_owned());
    let mesh_sel = SceneMeshBuilder::build(&map_detail, &sel, &overlays, &dims, false);
    assert!(
        mesh_sel.line_vertices.len() > mesh_clean.line_vertices.len(),
        "selected func_detail must still show selection outline"
    );

    // Interactive brush entities (e.g. func_button) keep their outline even when unselected.
    let mut map_btn = Map::new();
    let btn = Block::from_aabb(
        "btn_b1",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(32.0, 32.0, 32.0),
        "dev/reflectivity_50",
    )
    .expect("btn block");
    map_btn
        .entities
        .push(Entity::brush("ent_btn", "func_button", vec![btn]));
    let mesh_btn = SceneMeshBuilder::build(
        &map_btn,
        &SelectionState::default(),
        &overlays,
        &dims,
        false,
    );
    assert!(
        mesh_btn.line_vertices.len() > mesh_clean.line_vertices.len(),
        "unselected func_button should keep its brush-entity outline"
    );
}

#[test]
fn model_bvh_picking_passes_through_empty_tree_air_and_live_drag_shifts_meshes() {
    use omni_view::{
        BvhTriInput, TriBvh, ViewModelAsset, ViewModelSubmesh, ViewModelVertex,
        entity_model_lookup_key,
    };
    use std::sync::Arc;

    let mut map = Map::new();
    let tree = Entity::point("tree_1", "prop_static")
        .with_property("model", "models/test/tall_spruce.mdl")
        .with_property("origin", "0 0 0");
    let tree_key = entity_model_lookup_key(&tree);
    map.entities.push(tree);

    // Rock sits behind the empty left air of the tree's 480x480x800 OBB (x = -160, y = 260).
    let rock_blk = Block::from_aabb(
        "rock_blk",
        DVec3::new(-200.0, 220.0, 0.0),
        DVec3::new(-120.0, 300.0, 80.0),
        "bigcannon/rock_slate",
    )
    .expect("rock");
    map.entities
        .push(Entity::brush("rock_1", "func_detail", vec![rock_blk]));

    // Tree has a huge 480x480x800 OBB, but its actual trunk geometry is only x in [-20, 20].
    let mut model_bounds = BTreeMap::new();
    model_bounds.insert(
        tree_key.clone(),
        ([-240.0, -240.0, 0.0], [240.0, 240.0, 800.0]),
    );

    let trunk_tris = vec![
        BvhTriInput {
            v0: DVec3::new(-20.0, -20.0, 0.0),
            v1: DVec3::new(20.0, -20.0, 0.0),
            v2: DVec3::new(20.0, -20.0, 800.0),
            payload: 0,
        },
        BvhTriInput {
            v0: DVec3::new(-20.0, -20.0, 0.0),
            v1: DVec3::new(20.0, -20.0, 800.0),
            v2: DVec3::new(-20.0, -20.0, 800.0),
            payload: 0,
        },
    ];
    let mut model_bvhs = BTreeMap::new();
    model_bvhs.insert(tree_key.clone(), Arc::new(TriBvh::build(&trunk_tris)));

    let picker = ScenePicker::build_with_model_meshes(
        &map,
        &BTreeSet::new(),
        &model_bounds,
        &model_bvhs,
        false,
    );

    // Ray through empty OBB air at x = -160 passes straight through to `rock_1` behind!
    let hit_rock = picker
        .pick(Ray {
            origin: DVec3::new(-160.0, -400.0, 40.0),
            dir: DVec3::Y,
        })
        .expect("should hit rock behind empty tree OBB air");
    assert_eq!(hit_rock.id(), "rock_1");

    // Ray straight at trunk x = 0 hits `tree_1`!
    let hit_tree = picker
        .pick(Ray {
            origin: DVec3::new(0.0, -400.0, 40.0),
            dir: DVec3::Y,
        })
        .expect("should hit tree trunk");
    assert_eq!(hit_tree.id(), "tree_1");

    // Live move preview shifts BOTH selected model_instances AND selected brush vertices!
    let mut models = BTreeMap::new();
    models.insert(
        tree_key.clone(),
        ViewModelAsset {
            key: tree_key,
            submeshes: vec![ViewModelSubmesh {
                vertices: vec![
                    ViewModelVertex {
                        position: [-20.0, -20.0, 0.0],
                        normal: [0.0, -1.0, 0.0],
                        uv: [0.0, 0.0],
                    },
                    ViewModelVertex {
                        position: [20.0, -20.0, 0.0],
                        normal: [0.0, -1.0, 0.0],
                        uv: [1.0, 0.0],
                    },
                    ViewModelVertex {
                        position: [0.0, -20.0, 400.0],
                        normal: [0.0, -1.0, 0.0],
                        uv: [0.5, 1.0],
                    },
                ],
                indices: vec![0, 1, 2],
                material: "dev/tree".to_owned(),
                alpha_test: false,
                translucent: false,
                no_cull: false,
                unlit: false,
                tint_rgb: [1.0, 1.0, 1.0],
            }],
            bounds_min: [-240.0, -240.0, 0.0],
            bounds_max: [240.0, 240.0, 800.0],
        },
    );
    let mut sel = SelectionState::default();
    sel.selected_entities.insert("tree_1".to_owned());
    sel.selected_entities.insert("rock_1".to_owned());
    let overlays = OverlayState {
        move_preview_delta: Some(DVec3::new(128.0, -64.0, 32.0)),
        ..OverlayState::default()
    };
    let mesh = SceneMeshBuilder::build_with_models(
        &map,
        &sel,
        &overlays,
        &BTreeMap::new(),
        &models,
        false,
    );
    assert_eq!(mesh.model_instances.len(), 1);
    let m = mesh.model_instances[0].transform;
    let inst_pos = DVec3::new(f64::from(m[12]), f64::from(m[13]), f64::from(m[14]));
    assert!(
        (inst_pos - DVec3::new(128.0, -64.0, 32.0)).length() < 1e-3,
        "selected model instance must move live during drag, got {inst_pos:?}"
    );
    let min_rock_x = mesh
        .solid_vertices
        .iter()
        .map(|v| v.position[0])
        .fold(f32::INFINITY, f32::min);
    assert!(
        (min_rock_x - (-72.0)).abs() < 1e-3,
        "selected brush rock vertices must shift live by +128 X (-200 -> -72), got {min_rock_x}"
    );
}
