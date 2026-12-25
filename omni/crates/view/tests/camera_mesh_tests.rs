use std::collections::{BTreeMap, BTreeSet};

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
fn pure_std_png_encoder_multi_block_and_crc_validation() {
    // 200x100 RGBA = 80,100 raw bytes -> exercises multi-DEFLATE stored blocks (> 65,535 bytes).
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
}

fn parse_and_validate_png(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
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
    if idat.len() < 6 || idat[0] != 0x78 || idat[1] != 0x01 {
        return Err("invalid zlib header".to_owned());
    }

    let mut raw = Vec::new();
    let mut zpos = 2usize;
    let zend = idat.len() - 4;
    loop {
        if zpos + 5 > zend {
            return Err("truncated DEFLATE stored block".to_owned());
        }
        let bfinal = idat[zpos];
        let blen = u16::from_le_bytes([idat[zpos + 1], idat[zpos + 2]]);
        let bnlen = u16::from_le_bytes([idat[zpos + 3], idat[zpos + 4]]);
        if blen != !bnlen {
            return Err("invalid DEFLATE NLEN".to_owned());
        }
        zpos += 5;
        let end = zpos + (blen as usize);
        if end > zend {
            return Err("DEFLATE block overruns payload".to_owned());
        }
        raw.extend_from_slice(&idat[zpos..end]);
        zpos = end;
        if bfinal == 1 {
            break;
        }
    }
    let stored_adler = u32::from_be_bytes(idat[zend..].try_into().unwrap());
    if stored_adler != test_adler32(&raw) {
        return Err("Adler-32 checksum mismatch".to_owned());
    }

    let stride = (width as usize) * 4;
    let mut rgba = Vec::with_capacity(stride * (height as usize));
    for y in 0..(height as usize) {
        let row_start = y * (stride + 1);
        if raw[row_start] != 0 {
            return Err("unexpected scanline filter".to_owned());
        }
        rgba.extend_from_slice(&raw[row_start + 1..row_start + 1 + stride]);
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

fn test_adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}
