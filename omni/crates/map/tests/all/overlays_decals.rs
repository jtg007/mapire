//! Projection, side binding and transforms of `info_overlay` and `infodecal`.

use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{
    Block, DisplacementGrid, Entity, Map, OverlayFrame, ProjectedOverlay, faces_under_overlay,
    project_overlays,
};

const TOP: usize = 5;

fn slab(id: &str, min: [f64; 3], max: [f64; 3], first_side: u64) -> Block {
    let mut block = Block::from_aabb(
        id,
        DVec3::from_array(min),
        DVec3::from_array(max),
        "nature/grass",
    )
    .expect("block");
    for (i, face) in block.faces.iter_mut().enumerate() {
        face.vmf_side_id = Some(first_side + i as u64);
    }
    block
}

fn overlay(frame: &OverlayFrame, sides: &str) -> Entity {
    let mut entity = Entity::point("o", "info_overlay")
        .with_property("material", "overlays/darkedge")
        .with_property("sides", sides);
    frame.write_to(&mut entity.properties);
    entity
}

fn project(map: &Map) -> Vec<ProjectedOverlay> {
    project_overlays(map, &BTreeSet::new(), &|_| [32.0, 64.0])
}

fn area(overlay: &ProjectedOverlay) -> f64 {
    overlay
        .polygons
        .iter()
        .map(|poly| {
            (1..poly.len() - 1)
                .map(|i| {
                    let (a, b, c) = (poly[0].position, poly[i].position, poly[i + 1].position);
                    (b - a).cross(c - a).length() * 0.5
                })
                .sum::<f64>()
        })
        .sum()
}

#[test]
fn overlay_is_clipped_to_the_faces_it_is_bound_to() {
    let mut map = Map::default();
    map.blocks
        .push(slab("a", [0.0, 0.0, 0.0], [128.0, 128.0, 16.0], 1));
    map.blocks
        .push(slab("b", [128.0, 0.0, 0.0], [256.0, 128.0, 16.0], 11));
    let frame = OverlayFrame::on_surface(DVec3::new(128.0, 64.0, 16.0), DVec3::Z, [64.0; 2], 0.0);

    map.entities = vec![overlay(&frame, "6")];
    assert!(
        (area(&project(&map)[0]) - 32.0 * 64.0).abs() < 1e-6,
        "only the left half"
    );
    map.entities = vec![overlay(&frame, "6 16")];
    let both = project(&map);
    assert_eq!(both[0].polygons.len(), 2);
    assert!((area(&both[0]) - 64.0 * 64.0).abs() < 1e-6);

    // West edge carries U 0, east edge U 1; the north edge is the texture top (V 0).
    for v in both[0].polygons.iter().flatten() {
        assert!((v.uv[0] - (v.position.x - 96.0) / 64.0).abs() < 1e-9);
        assert!((v.uv[1] - (96.0 - v.position.y) / 64.0).abs() < 1e-9);
        assert!((v.position.z - 16.0).abs() < 1e-9);
    }
}

#[test]
fn placing_finds_flush_neighbours_but_no_walls_tools_or_lower_floors() {
    let mut map = Map::default();
    map.blocks
        .push(slab("a", [0.0, 0.0, 0.0], [128.0, 128.0, 16.0], 1));
    map.blocks
        .push(slab("b", [128.0, 0.0, 0.0], [256.0, 128.0, 16.0], 11));
    map.blocks
        .push(slab("low", [0.0, -128.0, -64.0], [256.0, 0.0, -48.0], 21));
    let mut tool = slab("tool", [0.0, 128.0, 0.0], [256.0, 256.0, 16.0], 31);
    for face in &mut tool.faces {
        face.material = "TOOLS/TOOLSNODRAW".into();
    }
    map.blocks.push(tool);
    let frame = OverlayFrame::on_surface(DVec3::new(128.0, 64.0, 16.0), DVec3::Z, [200.0; 2], 0.0);
    let faces: Vec<_> = faces_under_overlay(&map, &frame)
        .into_iter()
        .map(|f| (f.block_index, f.face_index))
        .collect();
    assert_eq!(faces, vec![(0, TOP), (1, TOP)]);
}

#[test]
fn decal_wraps_from_floor_to_wall_only_when_close() {
    let mut map = Map::default();
    map.blocks
        .push(slab("floor", [0.0, 0.0, -16.0], [256.0, 256.0, 0.0], 1));
    map.blocks
        .push(slab("wall", [-16.0, 0.0, 0.0], [0.0, 256.0, 128.0], 11));
    let decal = |origin: &str| {
        Entity::point("d", "infodecal")
            .with_property("texture", "decals/blood1")
            .with_property("origin", origin)
    };
    map.entities = vec![decal("0 128 64")];
    let on_wall = project(&map);
    assert!((area(&on_wall[0]) - 32.0 * 64.0).abs() < 1e-6);
    for v in on_wall[0].polygons.iter().flatten() {
        assert!(
            (v.uv[1] - (96.0 - v.position.z) / 64.0).abs() < 1e-9,
            "top is up"
        );
        assert!((v.normal - DVec3::X).length() < 1e-9);
    }
    map.entities = vec![decal("2 128 2")];
    let normals: BTreeSet<_> = project(&map)[0]
        .polygons
        .iter()
        .map(|p| (p[0].normal.x as i32, p[0].normal.z as i32))
        .collect();
    // Like in Source, buried faces within reach get the decal too; nobody can see those.
    assert!(normals.is_superset(&BTreeSet::from([(1, 0), (0, 1)])));
    map.entities = vec![decal("128 128 40")];
    assert!(project(&map).is_empty(), "a floating decal draws nothing");
}

#[test]
fn overlays_and_decals_follow_displacement_height() {
    let mut map = Map::default();
    let mut block = slab("terrain", [0.0, 0.0, -16.0], [256.0, 256.0, 0.0], 1);
    let mut grid = DisplacementGrid::flat(3, [0.0, 0.0, 0.0]).expect("grid");
    let side = grid.side();
    for r in 0..side {
        for c in 0..side {
            let i = grid.idx(r, c);
            grid.normals[i] = [0.0, 0.0, 1.0];
            grid.distances[i] = 40.0;
        }
    }
    block.faces[TOP].displacement = Some(std::sync::Arc::new(grid));
    map.blocks.push(block);

    let frame = OverlayFrame::on_surface(DVec3::new(128.0, 128.0, 40.0), DVec3::Z, [96.0; 2], 45.0);
    let faces = faces_under_overlay(&map, &frame);
    assert_eq!(faces.len(), 1);
    assert_eq!(faces[0].face_index, TOP);
    map.entities = vec![
        overlay(&frame, "6"),
        Entity::point("d", "infodecal")
            .with_property("texture", "decals/blood1")
            .with_property("origin", "128 128 40"),
    ];
    let out = project(&map);
    assert_eq!(out.len(), 2);
    assert!(
        (area(&out[0]) - 96.0 * 96.0).abs() < 1e-3,
        "{}",
        area(&out[0])
    );
    assert!((area(&out[1]) - 32.0 * 64.0).abs() < 1e-3);
    assert!(
        out.iter()
            .flat_map(|o| o.polygons.iter().flatten())
            .all(|v| (v.position.z - 40.0).abs() < 1e-6)
    );
}

#[test]
fn free_quads_keep_their_area_and_texture_corners() {
    let mut map = Map::default();
    map.blocks
        .push(slab("a", [-256.0, -256.0, 0.0], [256.0, 256.0, 16.0], 1));
    let mut frame = OverlayFrame::on_surface(DVec3::new(0.0, 0.0, 16.0), DVec3::Z, [128.0; 2], 0.0);
    // Dent the north-east corner inwards so the quad is concave.
    frame.corners[2] = glam::DVec2::new(-20.0, -20.0);
    let shoelace: f64 = (0..4)
        .map(|i| frame.corners[i].perp_dot(frame.corners[(i + 1) % 4]))
        .sum::<f64>()
        .abs()
        * 0.5;
    map.entities = vec![overlay(&frame, "6")];
    let out = project(&map);
    assert!(
        (area(&out[0]) - shoelace).abs() < 1e-3,
        "{} vs {shoelace}",
        area(&out[0])
    );
    for v in out[0].polygons.iter().flatten() {
        assert!(
            v.uv.iter().all(|c| (-1e-9..=1.0 + 1e-9).contains(c)),
            "{:?}",
            v.uv
        );
    }
}

#[test]
fn rotating_and_flipping_an_overlay_moves_its_rectangle() {
    let frame = OverlayFrame::on_surface(DVec3::new(64.0, 0.0, 32.0), DVec3::X, [64.0, 32.0], 0.0);
    let mut entity = overlay(&frame, "2");
    entity.rotate_around(DVec3::ZERO, 90.0).expect("rotate");
    let turned = OverlayFrame::from_entity(&entity).expect("frame");
    assert!((turned.normal - DVec3::Y).length() < 1e-4);
    assert!((turned.origin - DVec3::new(0.0, 64.0, 32.0)).length() < 1e-3);
    assert!(turned.rotation_deg() < 1e-3, "still upright");
    assert!(!entity.properties.contains_key("angles"));
    entity.flip_around(DVec3::ZERO, DVec3::Y).expect("flip");
    let flipped = OverlayFrame::from_entity(&entity).expect("frame");
    assert!((flipped.normal + DVec3::Y).length() < 1e-4);
    assert!(flipped.u.cross(flipped.v).dot(flipped.normal) > 0.99);
    assert_eq!(entity.origin(), Some(flipped.origin));
}
