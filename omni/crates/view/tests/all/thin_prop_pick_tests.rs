use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, Entity, Map};
use omni_view::{BvhTriInput, Ray, ScenePicker, TriBvh, entity_model_lookup_key};

#[test]
fn thin_prop_bvh_hits_triangles_flush_on_obb_boundary_and_point_only_pick_works() {
    let mut map = Map::new();
    let lamp = Entity::point("lamp_1", "prop_static")
        .with_property("model", "models/props_c17/lamppost03a_on.mdl")
        .with_property("origin", "0 0 0");
    let lamp_key = entity_model_lookup_key(&lamp);
    map.entities.push(lamp);

    map.blocks.push(
        Block::from_aabb(
            "bg_wall",
            DVec3::new(-400.0, 200.0, 0.0),
            DVec3::new(400.0, 300.0, 500.0),
            "dev/reflectivity_50",
        )
        .expect("bg wall"),
    );

    let mut model_bounds = BTreeMap::new();
    model_bounds.insert(lamp_key.clone(), ([-4.0, -4.0, 0.0], [4.0, 4.0, 450.0]));
    let pole_tris = vec![
        BvhTriInput {
            v0: DVec3::new(-4.0, -4.0, 0.0),
            v1: DVec3::new(4.0, -4.0, 0.0),
            v2: DVec3::new(4.0, -4.0, 450.0),
            payload: 0,
        },
        BvhTriInput {
            v0: DVec3::new(-4.0, -4.0, 0.0),
            v1: DVec3::new(4.0, -4.0, 450.0),
            v2: DVec3::new(-4.0, -4.0, 450.0),
            payload: 0,
        },
    ];
    let mut model_bvhs = BTreeMap::new();
    model_bvhs.insert(lamp_key, Arc::new(TriBvh::build(&pole_tris)));

    let picker = ScenePicker::build_with_model_meshes(
        &map,
        &BTreeSet::new(),
        &model_bounds,
        &model_bvhs,
        false,
    );

    let ray = Ray {
        origin: DVec3::new(0.0, -300.0, 225.0),
        dir: DVec3::Y,
    };
    let hit = picker
        .pick(ray)
        .expect("ray hitting triangle flush on OBB boundary must not be clipped");
    assert_eq!(hit.id(), "lamp_1");

    let point_hit = picker
        .pick_point_entity_with_cutaway(ray, 499.0, None)
        .expect("point-only pick within background distance must hit lamppost");
    assert_eq!(point_hit.id(), "lamp_1");

    assert!(
        picker
            .pick_point_entity_with_cutaway(ray, 150.0, None)
            .is_none(),
        "point-only pick must ignore entities farther than max_dist"
    );
}
