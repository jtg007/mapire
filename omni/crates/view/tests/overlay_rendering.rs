//! Overlays and decals on the GPU: position, orientation, transparency and picking.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{Block, Entity, Map, OverlayFrame};
use omni_view::{
    Camera, OffscreenRenderer, RenderOptions, ScenePicker, TextureUpload, ViewKind, image_is_lost,
    project_world_to_norm,
};

const SIZE: u32 = 400;
const IMAGE: &str = "decals/test_arrow";

/// Red top half, green bottom half, fully transparent right quarter.
fn test_image() -> TextureUpload {
    let mut rgba8 = Vec::new();
    for y in 0..32 {
        for x in 0..32 {
            let rgb = if y < 16 { [255, 0, 0] } else { [0, 255, 0] };
            rgba8.extend_from_slice(&rgb);
            rgba8.push(if x < 24 { 255 } else { 0 });
        }
    }
    TextureUpload {
        material: IMAGE.to_owned(),
        width: 32,
        height: 32,
        rgba8,
    }
}

/// A wall facing south (`-Y`) with one overlay in the middle.
fn wall_with_overlay(rotation_deg: f64) -> Map {
    let mut wall = Block::from_aabb(
        "wall",
        DVec3::new(-256.0, 0.0, -256.0),
        DVec3::new(256.0, 32.0, 256.0),
        "concrete/wall",
    )
    .expect("wall");
    for (i, face) in wall.faces.iter_mut().enumerate() {
        face.vmf_side_id = Some(i as u64 + 1);
    }
    let sides = wall
        .faces
        .iter()
        .find(|f| f.plane.normal.y < -0.9)
        .and_then(|f| f.vmf_side_id)
        .expect("south side");
    let mut overlay = Entity::point("sign", "info_overlay")
        .with_property("material", IMAGE)
        .with_property("sides", sides.to_string());
    OverlayFrame::on_surface(DVec3::ZERO, -DVec3::Y, [128.0, 128.0], rotation_deg)
        .write_to(&mut overlay.properties);
    let mut map = Map::new();
    map.blocks.push(wall);
    map.entities.push(overlay);
    map
}

fn front_camera() -> Camera {
    let mut camera = Camera::default_for(ViewKind::Perspective3D);
    camera.look_at(DVec3::new(0.0, -300.0, 0.0), DVec3::ZERO);
    camera
}

fn pixel(rgba: &[u8], camera: &Camera, at: DVec3) -> [i32; 3] {
    let norm = project_world_to_norm(camera, at, 1.0).expect("visible");
    let (x, y) = (
        (norm[0] * f64::from(SIZE)) as usize,
        (norm[1] * f64::from(SIZE)) as usize,
    );
    let i = (y * SIZE as usize + x) * 4;
    [rgba[i], rgba[i + 1], rgba[i + 2]].map(i32::from)
}

fn is_red(p: [i32; 3]) -> bool {
    p[0] > p[1] + 40 && p[0] > p[2] + 40
}

fn is_green(p: [i32; 3]) -> bool {
    p[1] > p[0] + 40 && p[1] > p[2] + 40
}

#[test]
fn overlays_appear_upright_with_transparent_parts() {
    let Ok(mut gpu) = OffscreenRenderer::new() else {
        eprintln!("no GPU adapter, skipped");
        return;
    };
    let camera = front_camera();
    let opts = RenderOptions {
        width: SIZE,
        height: SIZE,
        ..RenderOptions::default()
    };
    gpu.upload_decal_texture(&test_image(), [64.0, 64.0]);

    let upright = gpu
        .render_rgba(&wall_with_overlay(0.0), &camera, &opts)
        .expect("render");
    // Seen from the south, east (+X) is on the right.
    let at = |x, z| DVec3::new(x, 0.0, z);
    assert!(is_red(pixel(&upright, &camera, at(-32.0, 32.0))));
    assert!(is_green(pixel(&upright, &camera, at(-32.0, -32.0))));
    let hole = pixel(&upright, &camera, at(52.0, 32.0));
    assert!(
        !is_red(hole) && !is_green(hole),
        "transparent part: {hole:?}"
    );
    let outside = pixel(&upright, &camera, at(-90.0, 0.0));
    assert!(
        !is_red(outside) && !is_green(outside),
        "outside: {outside:?}"
    );

    let turned = gpu
        .render_rgba(&wall_with_overlay(180.0), &camera, &opts)
        .expect("render");
    assert!(is_green(pixel(&turned, &camera, at(32.0, 32.0))));
    assert!(is_red(pixel(&turned, &camera, at(32.0, -32.0))));
}

#[test]
fn images_can_be_clicked_and_missing_surfaces_are_detected() {
    let mut map = wall_with_overlay(0.0);
    let sizes = BTreeMap::new();
    let hidden = BTreeSet::new();
    let camera = front_camera();
    let pick = |map: &Map, norm: [f64; 2]| {
        ScenePicker::build(map, &hidden)
            .with_surface_images(map, &hidden, &sizes)
            .pick(camera.screen_ray(norm[0], norm[1], 1.0))
            .map(|hit| hit.id().to_owned())
    };
    assert_eq!(pick(&map, [0.5, 0.5]).as_deref(), Some("sign"));
    assert_eq!(pick(&map, [0.12, 0.5]).as_deref(), Some("wall"));
    assert!(!image_is_lost(&map, "sign", &sizes));

    map.entities[0]
        .properties
        .insert("sides".to_owned(), "4711".to_owned());
    assert!(image_is_lost(&map, "sign", &sizes));
}
